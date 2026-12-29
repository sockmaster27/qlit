use std::mem;
use std::{borrow::Borrow, fmt::Debug};

#[cfg(feature = "rand")]
use rand::{Rng, RngExt};

use crate::utils::{bitmask, flip_bit, set_bit, unset_bit};

type BitBlock = u8;
const BLOCK_SIZE: usize = mem::size_of::<BitBlock>() * 8;

#[derive(Clone, PartialEq, Eq)]
pub struct BitString {
    length: usize,
    inner: Vec<BitBlock>,
}
impl BitString {
    pub fn zero(length: usize) -> Self {
        let block_length = length.div_ceil(BLOCK_SIZE);
        Self {
            length,
            inner: vec![0; block_length],
        }
    }
    pub fn from_u8_ltr(s: u8) -> Self {
        Self {
            length: 8,
            inner: vec![s],
        }
    }
    pub fn from_u16_ltr(s: u16) -> Self {
        Self {
            length: 16,
            inner: s.to_be_bytes().into(),
        }
    }
    pub fn from_u32_ltr(s: u32) -> Self {
        Self {
            length: 32,
            inner: s.to_be_bytes().into(),
        }
    }
    pub fn from_u64_ltr(s: u64) -> Self {
        Self {
            length: 64,
            inner: s.to_be_bytes().into(),
        }
    }
    pub fn from_u128_ltr(s: u128) -> Self {
        Self {
            length: 128,
            inner: s.to_be_bytes().into(),
        }
    }
    #[cfg(feature = "rand")]
    pub fn random(length: usize, rng: &mut impl Rng) -> Self {
        Self {
            length,
            inner: rng
                .random_iter()
                .take(length.div_ceil(BLOCK_SIZE))
                .collect(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.length
    }

    /// Returns (block_index, bit_index) pair for the i'th bit in the string.
    ///
    /// # Panics
    /// If `i >= self.length`. It can therefore be trusted that the returned block_index is inside the bounds of 'self.inner'.
    #[inline]
    fn index(&self, i: usize) -> (usize, usize) {
        let len = self.length;
        assert!(
            i < len,
            "index out of bounds: the len is {len} but the index is {i}"
        );
        let block_index = i / BLOCK_SIZE;
        let bit_index = i % BLOCK_SIZE;
        (block_index, bit_index)
    }

    #[inline]
    pub fn get(&self, i: usize) -> bool {
        let (block_index, bit_index) = self.index(i);
        let bit_mask: BitBlock = bitmask(bit_index);
        // SAFETY: Bounds check performed by self.index
        unsafe { (self.inner.get_unchecked(block_index) & bit_mask) != 0 }
    }
    #[inline]
    pub fn set(&mut self, i: usize) {
        let (block_index, bit_index) = self.index(i);
        // SAFETY: Bounds check performed by self.index
        unsafe {
            *self.inner.get_unchecked_mut(block_index) =
                set_bit(*self.inner.get_unchecked(block_index), bit_index);
        }
    }
    #[inline]
    pub fn unset(&mut self, i: usize) {
        let (block_index, bit_index) = self.index(i);
        // SAFETY: Bounds check performed by self.index
        unsafe {
            *self.inner.get_unchecked_mut(block_index) =
                unset_bit(*self.inner.get_unchecked(block_index), bit_index);
        }
    }

    #[inline]
    pub fn slice(&self) -> BitStringSlice<'_> {
        BitStringSlice {
            length: self.length,
            inner: &self.inner,
        }
    }
    #[inline]
    pub fn iter(&self) -> BitStringIter<'_> {
        BitStringIter { inner: &self, i: 0 }
    }
}
impl<B: Borrow<bool>> FromIterator<B> for BitString {
    fn from_iter<T: IntoIterator<Item = B>>(iter: T) -> Self {
        let iter = iter.into_iter();
        let (s, _) = iter.size_hint();
        let mut inner = Vec::with_capacity(s.div_ceil(BLOCK_SIZE));
        let mut length = 0;
        let mut block = 0;
        let mut bit_index = 0;
        for b in iter {
            length += 1;
            if *b.borrow() {
                block = set_bit(block, bit_index);
            }
            bit_index += 1;
            if bit_index == BLOCK_SIZE {
                inner.push(block);
                block = 0;
                bit_index = 0;
            }
        }
        if bit_index != 0 {
            inner.push(block);
        }
        inner.shrink_to_fit();
        Self { length, inner }
    }
}
impl<T: AsRef<[bool]>> From<T> for BitString {
    #[inline]
    fn from(value: T) -> Self {
        Self::from_iter(value.as_ref())
    }
}
impl IntoIterator for BitString {
    type Item = bool;

    type IntoIter = BitStringIntoIter;

    fn into_iter(self) -> Self::IntoIter {
        Vec::into_iter(vec![true]);
        BitStringIntoIter { inner: self, i: 0 }
    }
}
pub struct BitStringIter<'a> {
    inner: &'a BitString,
    i: usize,
}
impl<'a> Iterator for BitStringIter<'a> {
    type Item = bool;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.i >= self.inner.length {
            return None;
        }
        let r = self.inner.get(self.i);
        self.i += 1;
        Some(r)
    }
}
#[derive(Clone)]
pub struct BitStringIntoIter {
    inner: BitString,
    i: usize,
}
impl Iterator for BitStringIntoIter {
    type Item = bool;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.i >= self.inner.length {
            return None;
        }
        let r = self.inner.get(self.i);
        self.i += 1;
        Some(r)
    }
}

#[derive(PartialEq, Eq)]
pub struct BitStringArray {
    string_length: usize,
    index: Vec<usize>,
    data: Vec<BitBlock>,
}
impl BitStringArray {
    pub fn new(string_length: usize, string_count: usize) -> Self {
        let string_block_length = string_length.div_ceil(BLOCK_SIZE);
        Self {
            string_length,
            index: vec![0; string_count],
            data: vec![0; string_block_length],
        }
    }

    /// The number of bytes allocated for each string of the given length.
    pub fn bytes_per_string(string_length: usize) -> usize {
        string_length.div_ceil(BLOCK_SIZE) * size_of::<BitBlock>()
    }

    #[cfg(test)]
    pub fn from_u8s_ltr(s: &[u8]) -> Self {
        Self {
            string_length: 8,
            index: (0..s.len()).collect(),
            data: s.to_owned(),
        }
    }
    // #[cfg(test)]
    // pub fn from_u16s_ltr(s: &[u16]) -> Self {
    //     Self {
    //         string_length: 16,
    //         index: (0..s.len()).collect(),
    //         data: s.iter().map(|x| x.to_be_bytes()).flatten().collect(),
    //     }
    // }

    #[inline]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    fn index(&self, i: usize, j: usize) -> (usize, usize) {
        debug_assert!(j < self.string_length);
        let string_block_length = self.string_length.div_ceil(BLOCK_SIZE);
        let block_index = self.index[i] * string_block_length + j / BLOCK_SIZE;
        let bit_index = j % BLOCK_SIZE;
        (block_index, bit_index)
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> bool {
        let (block_index, bit_index) = self.index(i, j);
        let bit_mask: BitBlock = bitmask(bit_index);
        (self.data[block_index] & bit_mask) != 0
    }
    #[inline]
    pub fn set(&mut self, i: usize, j: usize) {
        if !self.get(i, j) {
            self.flip(i, j);
        }
    }
    #[inline]
    pub fn unset(&mut self, i: usize, j: usize) {
        if self.get(i, j) {
            self.flip(i, j);
        }
    }
    /// Flip a single bit of the i'th string without affecting any other strings that share its data.
    fn flip(&mut self, i: usize, j: usize) {
        let string_block_length = self.string_length.div_ceil(BLOCK_SIZE);
        let unique = self.data.len() / string_block_length;

        let start = self.index[i] * string_block_length;
        self.data
            .extend_from_within(start..start + string_block_length);
        self.index[i] = unique;
        let (block_index, bit_index) = self.index(i, j);
        self.data[block_index] = flip_bit(self.data[block_index], bit_index);

        // The flipped string might already exist
        for x in 0..unique {
            if self.data_equal(x, unique) {
                self.index[i] = x;
                self.data.truncate(unique * string_block_length);
                return;
            }
        }
    }
    fn data_equal(&self, x: usize, y: usize) -> bool {
        let string_block_length = self.string_length.div_ceil(BLOCK_SIZE);
        for i in 0..string_block_length {
            let x_block_index = x * string_block_length + i;
            let y_block_index = y * string_block_length + i;
            if self.data[x_block_index] != self.data[y_block_index] {
                return false;
            }
        }
        true
    }
    #[inline]
    pub fn flip_all(&mut self, j: usize) {
        let string_block_length = self.string_length.div_ceil(BLOCK_SIZE);
        let unique = self.data.len() / string_block_length;
        for i in 0..unique {
            let block_index = i * string_block_length + j / BLOCK_SIZE;
            let bit_index = j % BLOCK_SIZE;
            self.data[block_index] = flip_bit(self.data[block_index], bit_index);
        }
    }
    #[inline]
    pub fn xor_all(&mut self, src: usize, dst: usize) {
        let string_block_length = self.string_length.div_ceil(BLOCK_SIZE);
        let unique = self.data.len() / string_block_length;
        for i in 0..unique {
            let src_block_index = i * string_block_length + src / BLOCK_SIZE;
            let src_bit_index = src % BLOCK_SIZE;
            let dst_block_index = i * string_block_length + dst / BLOCK_SIZE;
            let dst_bit_index = dst % BLOCK_SIZE;

            let src_bit_mask: BitBlock = bitmask(src_bit_index);
            if (self.data[src_block_index] & src_bit_mask) != 0 {
                self.data[dst_block_index] = flip_bit(self.data[dst_block_index], dst_bit_index);
            }
        }
    }
    #[inline]
    pub fn double(&mut self) {
        self.index.extend_from_within(..);
    }

    /// Get whether or not the bitstring at the i'th position of the array is identical to the one at i-1.
    /// Return false if i=0.
    #[inline]
    pub fn equal_to_previous(&self, i: usize) -> bool {
        if i == 0 {
            return false;
        }
        self.index[i - 1] == self.index[i]
    }
    #[inline]
    pub fn equal_within(&self, x: usize, y: usize) -> bool {
        self.index[x] == self.index[y]
    }

    #[inline]
    pub fn slice_string(&self, i: usize) -> BitStringSlice<'_> {
        let string_block_length = self.string_length.div_ceil(BLOCK_SIZE);
        let start = self.index[i] * string_block_length;
        BitStringSlice {
            length: self.string_length,
            inner: &self.data[start..start + string_block_length],
        }
    }
}
impl Debug for BitStringArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries((0..self.len()).map(|i| {
                self.slice_string(i)
                    .iter()
                    .map(|b| if b { '1' } else { '0' })
                    .collect::<String>()
            }))
            .finish()
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct BitStringSlice<'a> {
    length: usize,
    inner: &'a [BitBlock],
}
impl<'a> BitStringSlice<'a> {
    pub fn len(&self) -> usize {
        self.length
    }

    /// Returns (block_index, bit_index) pair for the i'th bit in the string.
    ///
    /// # Panics
    /// If `i >= self.length`. It can therefore be trusted that the returned block_index is inside the bounds of 'self.inner'.
    #[inline]
    fn index(&self, i: usize) -> (usize, usize) {
        let len = self.length;
        assert!(
            i < len,
            "index out of bounds: the len is {len} but the index is {i}"
        );
        let block_index = i / BLOCK_SIZE;
        let bit_index = i % BLOCK_SIZE;
        (block_index, bit_index)
    }

    #[inline]
    pub fn get(&self, i: usize) -> bool {
        let (block_index, bit_index) = self.index(i);
        let bit_mask: BitBlock = bitmask(bit_index);
        // SAFETY: Bounds check performed by self.index
        unsafe { (self.inner.get_unchecked(block_index) & bit_mask) != 0 }
    }

    #[inline]
    pub fn iter(&self) -> BitStringSliceIter<'_> {
        BitStringSliceIter { inner: &self, i: 0 }
    }
}
#[derive(Clone)]
pub struct BitStringSliceIter<'a> {
    inner: &'a BitStringSlice<'a>,
    i: usize,
}
impl<'a> Iterator for BitStringSliceIter<'a> {
    type Item = bool;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.i >= self.inner.length {
            return None;
        }
        let r = self.inner.get(self.i);
        self.i += 1;
        Some(r)
    }
}

// #[cfg(test)]
// mod test {
//     use super::*;

//     #[test]
//     fn double() {
//         let mut array =
//             BitStringArray::from_u16s_ltr(&[0b0110_1001_0110_1001, 0b0110_1001_1001_0110]);
//         array.double();
//         assert_eq!(
//             array,
//             BitStringArray::from_u16s_ltr(&[
//                 0b0110_1001_0110_1001,
//                 0b0110_1001_1001_0110,
//                 0b0110_1001_0110_1001,
//                 0b0110_1001_1001_0110
//             ])
//         );
//     }

//     #[test]
//     fn equal_to_previous1() {
//         let array = BitStringArray::from_u16s_ltr(&[
//             0b0000_0000_0000_0000,
//             0b0110_1001_1001_0110,
//             0b0110_1001_1001_0110,
//             0b0000_0000_0000_0000,
//         ]);
//         assert_eq!(array.equal_to_previous(0), false);
//     }
//     #[test]
//     fn equal_to_previous2() {
//         let array = BitStringArray::from_u16s_ltr(&[
//             0b0110_1001_0110_1001,
//             0b0110_1001_1001_0110,
//             0b0110_1001_1001_0110,
//             0b0000_0000_0000_0000,
//         ]);
//         assert_eq!(array.equal_to_previous(1), false);
//     }
//     #[test]
//     fn equal_to_previous3() {
//         let array = BitStringArray::from_u16s_ltr(&[
//             0b1001_0110_1001_0110,
//             0b0110_1001_1001_0110,
//             0b0110_1001_1001_0110,
//             0b0000_0000_0000_0000,
//         ]);
//         assert_eq!(array.equal_to_previous(2), true);
//     }
//     #[test]
//     fn equal_to_previous4() {
//         let array = BitStringArray::from_u16s_ltr(&[
//             0b0000_0000_0000_0000,
//             0b0110_1001_1001_0110,
//             0b0110_1001_1001_0110,
//             0b0000_0000_0000_0000,
//         ]);
//         assert_eq!(array.equal_to_previous(2), true);
//     }
// }
