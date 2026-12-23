use std::cmp::{max, min};
use std::fmt::Debug;
use std::mem;

use num_complex::Complex;
#[cfg(test)]
use rand::{Rng, RngExt};

use crate::bitstring::{BitStringArray, BitStringSlice};
#[cfg(feature = "gpu")]
use crate::utils::INDEX_TOO_LARGE;
use crate::utils::{bit_indices, bitmask, flip_bit, set_bit, unset_bit};

type BitBlock = u64;
const BLOCK_SIZE: usize = mem::size_of::<BitBlock>() * 8;

#[derive(Debug, PartialEq, Eq)]
enum Pauli {
    I,
    X,
    Y,
    Z,
}

/// An extended stabilizer tableau.
///
/// Able to represent a sequence of stabilizer states, differing by single-qubit Pauli rotations.
#[derive(Clone)]
pub struct ExtendedTableau {
    /// The number of qubits in the tableau.
    n: usize,
    /// The current number of active c-columns in the tableau.
    c_cols: usize,
    /// The extended stabilizer tableau,
    /// ```text
    /// P1 -> x1 x2 ... xn | z1 z2 ... zn | r | c1 c2 ... ct
    /// P2 -> x1 x2 ... xn | z1 z2 ... zn | r | c1 c2 ... ct
    /// ...
    /// Pn -> x1 x2 ... xn | z1 z2 ... zn | r | c1 c2 ... ct
    /// ```
    /// is laid out column-wise in the following way:
    /// ```text
    /// P1 -> x1 z1 x2 z2 ... xn zn | r | c1 c2 ... ct
    /// P2 -> x1 z1 x2 z2 ... xn zn | r | c1 c2 ... ct
    /// ...
    /// Pn -> x1 z1 x2 z2 ... xn zn | r | c1 c2 ... ct
    /// (E -> x1 z1 x2 z2 ... xn zn | r | c1 c2 ... ct)
    /// ```
    /// Note that the x and z columns are interleaved, and that an auxiliary row, E, is added at the end.
    /// This auxiliary row is assumed to be kept zeroed.
    tableau: Vec<BitBlock>,
    row_pivots: Vec<Option<usize>>,
    /// Buffer used to store the output of [`Self::coeff_ratios`] and [`Self::coeff_ratios_flipped_bit`].
    /// Must have length of at least 2^`c_cols` at all times.
    output: Vec<Complex<f64>>,
}
impl ExtendedTableau {
    /// Initialize a new tableau with `n` qubits in the initial zero state.
    /// This allocates an extended tableau with capacity for representing a total of 2^`capacity_log2` states.
    pub fn zero(n: usize, capacity_log2: usize) -> Self {
        let mut g = ExtendedTableau {
            n,
            c_cols: 0,
            tableau: vec![0; tableau_block_length(n, capacity_log2)],
            row_pivots: vec![None; n],
            output: vec![Complex::ZERO; 1 << capacity_log2],
        };
        g.reset_zero();
        g
    }

    /// The largest `capacity_log2` for which a tableau with `n` qubits takes up at most `max_bytes`.
    /// Returns 0 if there is none.
    pub fn max_capacity_log2(n: usize, max_bytes: u64) -> usize {
        // The number of c columns is itself bounded by the number of bits in a usize.
        let tableau_bytes =
            (tableau_block_length(n, usize::BITS as usize) * size_of::<BitBlock>()) as u64;
        // Allocations can't exceed isize::MAX, which matters on 32-bit platforms.
        let output_bytes = min(max_bytes, isize::MAX as u64).saturating_sub(tableau_bytes);
        let states = output_bytes / size_of::<Complex<f64>>() as u64;
        max(states, 1).ilog2() as usize
    }

    #[cfg(test)]
    pub fn random(n: usize, capacity_log2: usize, rng: &mut impl Rng) -> Self {
        let c_cols = capacity_log2;
        let mut tableau: Vec<BitBlock> = rng
            .random_iter()
            .take(tableau_block_length(n, c_cols))
            .collect();
        for j in 0..(n + n + 1 + c_cols) {
            let block_index = column_block_index(n, column_block_length(n) - 1, j);
            tableau[block_index] &= !0 << (BLOCK_SIZE - (n % BLOCK_SIZE));
        }
        ExtendedTableau {
            n,
            c_cols,
            tableau,
            row_pivots: vec![None; n],
            output: vec![Complex::ZERO; 1 << capacity_log2],
        }
    }

    /// Reset the tableau to the initial zero state with no active c-columns, keeping the allocated capacity.
    pub fn reset_zero(&mut self) {
        let n = self.n;
        self.tableau.fill(0);
        for i in 0..n {
            let block_index = z_column_block_index(n, i / BLOCK_SIZE, i);
            self.tableau[block_index] = bitmask(i % BLOCK_SIZE);
        }
        self.c_cols = 0;
        self.row_pivots.fill(None);
    }

    /// Return the number of states currently represented by the tableau.
    #[inline]
    pub fn contained_states(&self) -> usize {
        1 << self.c_cols
    }

    pub fn apply_s_gate(&mut self, a: usize) {
        let n = self.n;
        for i in 0..column_block_length(n) {
            let x = x_column_block_index(n, i, a);
            let z = z_column_block_index(n, i, a);
            let r = r_column_block_index(n, i);
            self.tableau[r] ^= self.tableau[x] & self.tableau[z];
            self.tableau[z] ^= self.tableau[x];
        }
    }
    pub fn apply_sdg_gate(&mut self, a: usize) {
        let n = self.n;
        for i in 0..column_block_length(n) {
            let x = x_column_block_index(n, i, a);
            let z = z_column_block_index(n, i, a);
            let r = r_column_block_index(n, i);
            self.tableau[z] ^= self.tableau[x];
            self.tableau[r] ^= self.tableau[x] & self.tableau[z];
        }
    }
    pub fn apply_h_gate(&mut self, a: usize) {
        let n = self.n;
        for i in 0..column_block_length(n) {
            let x = x_column_block_index(n, i, a);
            let z = z_column_block_index(n, i, a);
            let r = r_column_block_index(n, i);
            self.tableau[r] ^= self.tableau[x] & self.tableau[z];
            self.tableau.swap(z, x);
        }
    }
    pub fn apply_cnot_gate(&mut self, a: usize, b: usize) {
        let n = self.n;
        for i in 0..column_block_length(n) {
            let xa = x_column_block_index(n, i, a);
            let za = z_column_block_index(n, i, a);
            let xb = x_column_block_index(n, i, b);
            let zb = z_column_block_index(n, i, b);
            let r = r_column_block_index(n, i);
            self.tableau[r] ^=
                self.tableau[xa] & self.tableau[zb] & !(self.tableau[xb] ^ self.tableau[za]);
            self.tableau[za] ^= self.tableau[zb];
            self.tableau[xb] ^= self.tableau[xa];
        }
    }
    pub fn apply_cz_gate(&mut self, a: usize, b: usize) {
        let n = self.n;
        for i in 0..column_block_length(n) {
            let xa = x_column_block_index(n, i, a);
            let za = z_column_block_index(n, i, a);
            let xb = x_column_block_index(n, i, b);
            let zb = z_column_block_index(n, i, b);
            let r = r_column_block_index(n, i);
            self.tableau[r] ^=
                self.tableau[xa] & self.tableau[xb] & (self.tableau[za] ^ self.tableau[zb]);
            self.tableau[za] ^= self.tableau[xb];
            self.tableau[zb] ^= self.tableau[xa];
        }
    }
    pub fn apply_x_gate(&mut self, a: usize) {
        let n = self.n;
        for i in 0..column_block_length(n) {
            let z = z_column_block_index(n, i, a);
            let r = r_column_block_index(n, i);
            self.tableau[r] ^= self.tableau[z];
        }
    }
    pub fn apply_y_gate(&mut self, a: usize) {
        let n = self.n;
        for i in 0..column_block_length(n) {
            let x = x_column_block_index(n, i, a);
            let z = z_column_block_index(n, i, a);
            let r = r_column_block_index(n, i);
            self.tableau[r] ^= self.tableau[x] ^ self.tableau[z];
        }
    }
    pub fn apply_z_gate(&mut self, a: usize) {
        let n = self.n;
        for i in 0..column_block_length(n) {
            let x = x_column_block_index(n, i, a);
            let r = r_column_block_index(n, i);
            self.tableau[r] ^= self.tableau[x];
        }
    }

    pub fn fork_apply_z_gate(&mut self, a: usize) {
        let n = self.n;
        let c_cols = self.c_cols;
        let x = x_column_block_index(n, 0, a);
        let c = c_column_block_index(n, 0, c_cols);

        self.tableau.copy_within(x..(x + column_block_length(n)), c);
        self.c_cols += 1;
    }

    /// The coeff. ratio describes the ratio of the coefficients of `w1` and `w2`, such that
    /// ```text
    /// coeff_ratio(w1, w2) * coeff(w1) = coeff(w2)
    /// ```
    /// Respects the sign of the s'th state.
    pub fn coeff_ratio(
        &mut self,
        w1: &BitStringSlice,
        w2: &BitStringSlice,
        s: usize,
    ) -> Complex<f64> {
        let n = self.n;
        let c_cols = self.c_cols;
        debug_assert_eq!(w1.len(), n, "w1 must have length {n}");
        debug_assert_eq!(w2.len(), n, "w2 must have length {n}");

        let aux_row = n;
        let aux_block_index = aux_row / BLOCK_SIZE;
        let aux_bit_index = aux_row % BLOCK_SIZE;

        self.bring_into_rref();
        self.derive_ratio_stabilizer(w1, w2);
        let output = self.stabilizer_matrix_entry(aux_row, w1, w2, s);

        // Reset the auxiliary row.
        for j in 0..(n + n + 1 + c_cols) {
            let block_index = column_block_index(n, aux_block_index, j);
            self.tableau[block_index] = unset_bit(self.tableau[block_index], aux_bit_index);
        }
        output
    }
    /// Same as [`Self::coeff_ratios`] but for computing the individual ratios betwen an array of `w1s` corresponding to a state each, and a single `w2`.
    ///
    /// This function takes an array of basis states `w1s` with length at least equal to [`Self::contained_states`],
    /// and returns a slice of the coeff. ratios between each `w1s[s]` and `w2`,
    /// each respecting the state of the s'th state in the sequence.
    /// The output will have length exactly equal to [`Self::contained_states`].
    pub fn coeff_ratios(&mut self, w1s: &BitStringArray, w2: &BitStringSlice) -> &[Complex<f64>] {
        let n = self.n;
        let c_cols = self.c_cols;
        let contained_states = self.contained_states();
        debug_assert!(
            w1s.len() >= contained_states,
            "w1s must have length at least {contained_states}"
        );
        debug_assert_eq!(w2.len(), n, "w2 must have length {n}");

        let aux_row = n;
        let aux_block_index = aux_row / BLOCK_SIZE;
        let aux_bit_index = aux_row % BLOCK_SIZE;

        self.bring_into_rref();

        for s in 0..contained_states {
            if !w1s.equal_to_previous(s) {
                self.derive_ratio_stabilizer(&w1s.slice_string(s), w2);
            }

            self.output[s] = self.stabilizer_matrix_entry(aux_row, &w1s.slice_string(s), w2, s);
        }
        // Reset the auxiliary row.
        for j in 0..(n + n + 1 + c_cols) {
            let block_index = column_block_index(n, aux_block_index, j);
            self.tableau[block_index] = unset_bit(self.tableau[block_index], aux_bit_index);
        }
        &self.output[..contained_states]
    }
    /// Same as [`Self::coeff_ratios`], but for when each `w2` is equal to `w1s[s]` except for a single flipped bit.
    pub fn coeff_ratios_flipped_bit(
        &mut self,
        w1s: &BitStringArray,
        flipped_bit: usize,
    ) -> (Complex<f64>, Vec<bool>) {
        let contained_states = self.contained_states();

        match self.flipped_bit_row_index(flipped_bit) {
            None => (Complex::ZERO, vec![]),
            Some(row) => {
                let r = self.stabilizer_matrix_entry_phase_part(row);
                let mut signs = vec![];
                for s in 0..contained_states {
                    signs.push(self.stabilizer_matrix_entry_sign_part(
                        s,
                        row,
                        &w1s.slice_string(s),
                    ));
                }
                (r, signs)
            }
        }
    }
    /// Bring the tableau into RREF and find the row encoding the coeff. ratios between
    /// any basis state and that same basis state with `flipped_bit` flipped.
    ///
    /// Returns `None` if all of these ratios are zero.
    fn flipped_bit_row_index(&mut self, flipped_bit: usize) -> Option<usize> {
        let n = self.n;
        self.bring_into_rref();

        // Identify the row with a set bit in the given position.
        let row = self
            .row_pivots
            .iter()
            .position(|&p| p == Some(flipped_bit))?;
        if self.stabilizer_matrix_entry_is_zero(row, (0..n).map(|i| i == flipped_bit)) {
            return None;
        }
        Some(row)
    }

    /// Bring tableau's x part into reduced row echelon form by performing a series of row multiplications.
    ///
    /// This should take O(n^2) time, plus an additional O(n^2) time for each gate that has been applied since the last call to this function.
    fn bring_into_rref(&mut self) {
        let n = self.n;
        let c_cols = self.c_cols;

        // Bitmask with zeros in indices corresponding to rows where pivots have already been seen
        let mut pivot_mask: Vec<BitBlock> = vec![!0; column_block_length(n)];

        for col in 0..n {
            // Find pivot row.
            let mut pivot = None;
            let mut m = None;
            for block_index in 0..column_block_length(n) {
                let block = self.tableau[x_column_block_index(n, block_index, col)]
                    & pivot_mask[block_index];
                for bit_index in bit_indices(block) {
                    let row = BLOCK_SIZE * block_index + bit_index;
                    if m <= self.row_pivots[row] {
                        pivot = Some(row);
                        m = self.row_pivots[row]
                    }
                    self.row_pivots[row] = Some(col);
                }
            }

            if let Some(pivot) = pivot {
                let pivot_block_index = pivot / BLOCK_SIZE;
                let pivot_bit_index = pivot % BLOCK_SIZE;
                pivot_mask[pivot_block_index] =
                    unset_bit(pivot_mask[pivot_block_index], pivot_bit_index);
                self.row_pivots[pivot] = Some(col);

                for i in 0..column_block_length(n) {
                    // Bitmask blocking out the pivot row.
                    let pivot_mask = if i == pivot_block_index {
                        !bitmask::<BitBlock>(pivot_bit_index)
                    } else {
                        !0
                    };
                    // The bitmask with a 1 in the position of all rows that should be multiplied by the pivot.
                    let mask = self.tableau[x_column_block_index(n, i, col)] & pivot_mask;
                    if mask == 0 {
                        continue;
                    }

                    // Determine phase change caused by multiplication of the individual Pauli matrices.
                    // These phases are encoded with phase = 2*phase_bit2 + phase_bit1.
                    let mut phase_bit1: BitBlock = 0;
                    let mut phase_bit2: BitBlock = 0;
                    for col2 in 0..n {
                        let x1 = self.tableau[x_column_block_index(n, i, col2)];
                        let z1 = self.tableau[z_column_block_index(n, i, col2)];
                        // Fill these blocks with the bits in the pivot row.
                        let x2 = if self.x_bit(pivot, col2) { !0 } else { 0 };
                        let z2 = if self.z_bit(pivot, col2) { !0 } else { 0 };

                        apply_phase_shift(x1, z1, x2, z2, &mut phase_bit1, &mut phase_bit2);
                    }
                    // A valid stabilizer row can only ever have a prefix of +1 or -1.
                    // phase_bit1 being 1 implies a phase of either 1 or 3, making the prefix i or -i respectively.
                    // This should never be able to happen, and we cannot represent it.
                    debug_assert!(phase_bit1 == 0, "Imaginary sign");
                    // phase_bit2 = 1  =>  phase = 2  =>  i^2 = -1    flip the sign bit.
                    // phase_bit2 = 0  =>  phase = 0  =>  i^0 = +1    do nothing.
                    self.tableau[r_column_block_index(n, i)] ^= phase_bit2 & mask;

                    // XOR
                    for j in 0..(n + n + 1 + c_cols) {
                        if self.bit(pivot, j) {
                            self.tableau[column_block_index(n, i, j)] ^= mask;
                        }
                    }
                }
            }
        }

        // Reset the pivots of all-zero rows
        for (block_index, &block) in pivot_mask.iter().enumerate() {
            for bit_index in bit_indices(block) {
                let row = BLOCK_SIZE * block_index + bit_index;
                if row >= n {
                    return;
                }
                self.row_pivots[row] = None;
            }
        }
    }
    /// Derive a stabilizer which encodes the coeff. ratio between `w1` and `w2` and store it in the auxiliary row.
    ///
    /// Assumes that the tableau is in reduced row echelon form, established via [`Self::bring_into_rref`].
    fn derive_ratio_stabilizer(&mut self, w1: &BitStringSlice, w2: &BitStringSlice) {
        let n = self.n;
        let c_cols = self.c_cols;

        let aux_row = n;
        let aux_block_index = aux_row / BLOCK_SIZE;
        let aux_bit_index = aux_row % BLOCK_SIZE;

        let mut mask: Vec<BitBlock> = vec![0; column_block_length(n)];
        for row in 0..n {
            if let Some(q) = self.row_pivots[row]
                && w1.get(q) != w2.get(q)
            {
                let row_block_index = row / BLOCK_SIZE;
                let row_bit_index = row % BLOCK_SIZE;
                mask[row_block_index] = set_bit(mask[row_block_index], row_bit_index);
            }
        }
        // XOR
        for j in 0..(n + n + 1 + c_cols) {
            // Start by going block-wise, reducing to a single block
            let mut block: BitBlock = 0;
            for i in 0..column_block_length(n) {
                block ^= self.tableau[column_block_index(n, i, j)] & mask[i];
            }
            // Reduce last block:
            // The XOR of all bits in a block is just the parity
            let block_index = column_block_index(n, aux_block_index, j);
            self.tableau[block_index] = if block.count_ones() % 2 != 0 {
                set_bit(self.tableau[block_index], aux_bit_index)
            } else {
                unset_bit(self.tableau[block_index], aux_bit_index)
            };
        }
        // Determine phase change caused by multiplication of the individual Pauli matrices.
        // These phases are encoded with phase = 2*phase_bit2 + phase_bit1.
        let mut phase_bit1: BitBlock = 0;
        let mut phase_bit2: BitBlock = 0;
        for col in 0..n {
            let mut x1 = 0;
            let mut z1 = 0;
            // Reduce block-wise
            for i in 0..column_block_length(n) {
                let x2 = self.tableau[x_column_block_index(n, i, col)] & mask[i];
                let z2 = self.tableau[z_column_block_index(n, i, col)] & mask[i];
                apply_phase_shift(x1, z1, x2, z2, &mut phase_bit1, &mut phase_bit2);
                x1 ^= x2;
                z1 ^= z2;
            }
            // Reduce the final block by iteratively 'folding' it in half, e.g.
            // X
            // Y
            // Z    ZX = +iY
            // X -> XY = +iZ -> ZY = -iX
            for e in 1..=BLOCK_SIZE.ilog2() {
                let shift = BLOCK_SIZE / 2usize.pow(e);
                let x2 = x1 >> shift;
                let z2 = z1 >> shift;
                let low_mask = !0 >> (BLOCK_SIZE - shift);
                x1 &= low_mask;
                z1 &= low_mask;
                apply_phase_shift(x1, z1, x2, z2, &mut phase_bit1, &mut phase_bit2);
                x1 ^= x2;
                z1 ^= z2;
            }
        }
        let phase = (2 * phase_bit2.count_ones() + phase_bit1.count_ones()) % 4;
        debug_assert!(phase % 2 == 0, "Imaginary sign");
        if phase == 2 {
            let block_index = r_column_block_index(n, aux_block_index);
            self.tableau[block_index] = flip_bit(self.tableau[block_index], aux_bit_index);
        }
    }

    /// Returns true if and only if [`Self::stabilizer_matrix_entry`] returns [`Complex::ZERO`].
    ///
    /// `w1_xor_w2` should be equal to the bitwise XOR of `w1` and `w2`, i.e. for each bit, whether they differ or not.
    fn stabilizer_matrix_entry_is_zero<W>(&self, row: usize, mut w1_xor_w2: W) -> bool
    where
        W: Iterator<Item = bool>,
    {
        let n = self.n;

        for q in 0..n {
            let different = w1_xor_w2.next().unwrap();
            if self.x_bit(row, q) != different {
                return true;
            }
        }
        false
    }
    /// Computes the factor of [`Self::stabilizer_matrix_entry`] caused by the complex phase rotation
    /// contributed by each [`Pauli::Y`] element in the tensor product.
    fn stabilizer_matrix_entry_phase_part(&self, row: usize) -> Complex<f64> {
        let n = self.n;

        let mut res = Complex::ONE;
        for q in 0..n {
            if self.tensor_element(row, q) == Pauli::Y {
                res *= Complex::I
            }
        }
        res
    }
    /// Computes the factor of [`Self::stabilizer_matrix_entry`] caused by simple sign flips.
    ///
    /// This does *NOT* include the phase rotation caused by [`Pauli::Y`] elements,
    /// computed by [`Self::stabilizer_matrix_entry_phase_part`].
    fn stabilizer_matrix_entry_sign_part(&self, i: usize, row: usize, w1: &BitStringSlice) -> bool {
        let mut res = self.row_negative(i, row);
        for (q, b1) in w1.iter().enumerate() {
            if self.z_bit(row, q) && b1 {
                res = !res;
            }
        }
        res
    }
    /// Compute the entry of the row'th stabilizer matrix, `P[w2, w1]`, for the given basis state pair.
    ///
    /// This will respect the state of the s'th staate in the sequence.
    fn stabilizer_matrix_entry(
        &self,
        row: usize,
        w1: &BitStringSlice,
        w2: &BitStringSlice,
        s: usize,
    ) -> Complex<f64> {
        if self
            .stabilizer_matrix_entry_is_zero(row, w1.iter().zip(w2.iter()).map(|(b1, b2)| b1 != b2))
        {
            return Complex::ZERO;
        }
        let p = self.stabilizer_matrix_entry_phase_part(row);
        if self.stabilizer_matrix_entry_sign_part(s, row, w1) {
            -p
        } else {
            p
        }
    }
    /// This is the less clever version of [`Self::stabilizer_matrix_entry`],
    /// used only in testing to validate the more optimized version.
    #[cfg(test)]
    fn stabilizer_matrix_entry_reference(
        &self,
        row: usize,
        w1: &BitStringSlice,
        w2: &BitStringSlice,
        s: usize,
    ) -> Complex<f64> {
        let n = self.n;

        let mut res = if self.row_negative(s, row) {
            -Complex::ONE
        } else {
            Complex::ONE
        };
        let mut w1 = w1.iter();
        let mut w2 = w2.iter();
        for q in 0..n {
            // Note that we're indexing into the matrix at position P[w2, w1] (w2 and w1 are reversed).
            res *= match (
                self.tensor_element(row, q),
                w1.next().unwrap(),
                w2.next().unwrap(),
            ) {
                (Pauli::I, false, false) => Complex::ONE,
                (Pauli::I, true, true) => Complex::ONE,

                (Pauli::X, false, true) => Complex::ONE,
                (Pauli::X, true, false) => Complex::ONE,

                (Pauli::Y, false, true) => Complex::I,
                (Pauli::Y, true, false) => -Complex::I,

                (Pauli::Z, false, false) => Complex::ONE,
                (Pauli::Z, true, true) => -Complex::ONE,

                _ => return Complex::ZERO,
            };
        }
        res
    }
    /// Get whether the given row is negative or not, i.e. the contents of the sign bit.
    ///
    /// This will respect the sign of the s'th state.
    fn row_negative(&self, mut s: usize, row: usize) -> bool {
        let n = self.n;
        let row_block_index = row / BLOCK_SIZE;
        let row_bit_index = row % BLOCK_SIZE;
        let row_bitmask: BitBlock = bitmask(row_bit_index);
        let mut r = self.tableau[r_column_block_index(n, row_block_index)];
        let mut j = 0;
        while s != 0 {
            if s % 2 != 0 {
                r ^= self.tableau[c_column_block_index(n, row_block_index, j)];
            }
            s /= 2;
            j += 1;
        }
        r & row_bitmask != 0
    }

    /// Get the Pauli matrix corresponding to the q'th tensor element in the `row`'th row.
    fn tensor_element(&self, row: usize, q: usize) -> Pauli {
        let n = self.n;
        let row_block_index = row / BLOCK_SIZE;
        let row_bit_index = row % BLOCK_SIZE;
        let row_bitmask: BitBlock = bitmask(row_bit_index);

        let x = self.tableau[x_column_block_index(n, row_block_index, q)] & row_bitmask != 0;
        let z = self.tableau[z_column_block_index(n, row_block_index, q)] & row_bitmask != 0;

        match (x, z) {
            (false, false) => Pauli::I,
            (true, false) => Pauli::X,
            (true, true) => Pauli::Y,
            (false, true) => Pauli::Z,
        }
    }

    /// Get the value of the bit corresponding to the j'th column in the `row`'th row.
    #[inline]
    fn bit(&self, row: usize, j: usize) -> bool {
        let n = self.n;
        let row_block_index = row / BLOCK_SIZE;
        let row_bit_index = row % BLOCK_SIZE;
        let row_bitmask: BitBlock = bitmask(row_bit_index);
        self.tableau[column_block_index(n, row_block_index, j)] & row_bitmask != 0
    }
    /// Get the value of the x bit corresponding to the q'th tensor element in the `row`'th row.
    #[inline]
    fn x_bit(&self, row: usize, q: usize) -> bool {
        self.bit(row, 2 * q)
    }
    /// Get the value of the z bit corresponding to the q'th tensor element in the `row`'th row.
    #[inline]
    fn z_bit(&self, row: usize, q: usize) -> bool {
        self.bit(row, 2 * q + 1)
    }
    /// Get the value of the r bit corresponding to the `row`'th row.
    #[inline]
    fn r_bit(&self, row: usize) -> bool {
        let n = self.n;
        self.bit(row, n + n)
    }
    /// Get the value of the c bit corresponding to the j'th column in the `row`'th row.
    #[inline]
    fn c_bit(&self, row: usize, j: usize) -> bool {
        let n = self.n;
        self.bit(row, n + n + 1 + j)
    }
}
/// The parts of the tableau needed by the GPU simulator, in the form it consumes them.
#[cfg(feature = "gpu")]
impl ExtendedTableau {
    /// The size in bits of the blocks in the data produced for the GPU simulator.
    const SERIALIZED_BLOCK_SIZE: usize = u32::BITS as usize;

    /// Return the current number of active c-columns in the tableau.
    pub fn c_cols(&self) -> usize {
        self.c_cols
    }

    /// Bring the tableau into RREF and return all its active columns,
    /// along with the pivot of each row, encoded as the pivot column plus one (0 if the row has no pivot).
    ///
    /// The columns are laid out like [`Self::tableau`], but with 32-bit blocks,
    /// and each column having just enough blocks to hold `n` rows, i.e. leaving out the auxiliary row.
    pub fn serialize_rref(&mut self) -> (Vec<u32>, Vec<u32>) {
        let n = self.n;
        self.bring_into_rref();

        let serialized_column_length = n.div_ceil(Self::SERIALIZED_BLOCK_SIZE);
        let blocks = self.tableau[..tableau_block_length(n, self.c_cols)]
            .chunks_exact(column_block_length(n))
            .flat_map(|column| {
                // Rows are numbered from the most significant bit, so the high half comes first.
                column
                    .iter()
                    .flat_map(|&block: &u64| [(block >> u32::BITS) as u32, block as u32])
                    .take(serialized_column_length)
            })
            .collect();
        let pivots = self
            .row_pivots
            .iter()
            .map(|p| p.map_or(0, |q| u32::try_from(q).expect(INDEX_TOO_LARGE) + 1))
            .collect();
        (blocks, pivots)
    }

    /// Bring the tableau into RREF and return the row encoding the coeff. ratios between
    /// any basis state and that same basis state with `flipped_bit` flipped.
    ///
    /// Returns `None` if all of these ratios are zero.
    pub fn flipped_bit_row(&mut self, flipped_bit: usize) -> Option<FlippedBitRow> {
        let n = self.n;
        let row = self.flipped_bit_row_index(flipped_bit)?;

        let mut z = vec![0u32; n.div_ceil(Self::SERIALIZED_BLOCK_SIZE)];
        for q in (0..n).filter(|&q| self.z_bit(row, q)) {
            let block_index = q / Self::SERIALIZED_BLOCK_SIZE;
            z[block_index] = set_bit(z[block_index], q % Self::SERIALIZED_BLOCK_SIZE);
        }
        let phase = self.stabilizer_matrix_entry_phase_part(row);
        Some(FlippedBitRow {
            ratio: if self.r_bit(row) { -phase } else { phase },
            c_mask: (0..self.c_cols)
                .filter(|&j| self.c_bit(row, j))
                .fold(0, |mask, j| mask | (1 << j)),
            z,
        })
    }
}
/// See [`ExtendedTableau::flipped_bit_row`].
///
/// The coeff. ratio for a basis state `w` of the s'th state is `ratio`,
/// negated once for every bit set in `s & c_mask` and in `w & z`.
#[cfg(feature = "gpu")]
pub struct FlippedBitRow {
    /// The part of the coeff. ratio shared by all states and basis states.
    pub ratio: Complex<f64>,
    /// Bitmask where the j'th least significant bit holds the j'th c bit of the row.
    pub c_mask: u32,
    /// The z bits of the row, packed into 32-bit blocks with just enough room for one bit per qubit.
    pub z: Vec<u32>,
}

impl Debug for ExtendedTableau {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = self.n;
        let c_cols = self.c_cols;
        for row in 0..(n + 1) {
            write!(
                f,
                "\n\t{} -> ",
                if row == n {
                    "E".to_owned()
                } else {
                    self.row_pivots[row].map_or("-".to_owned(), |v| v.to_string())
                }
            )?;
            for q in 0..n {
                write!(f, "{} ", if self.x_bit(row, q) { "1" } else { "0" })?;
            }
            write!(f, "| ")?;
            for q in 0..n {
                write!(f, "{} ", if self.z_bit(row, q) { "1" } else { "0" })?;
            }
            write!(f, "| ")?;
            write!(f, "{} ", if self.r_bit(row) { "1" } else { "0" })?;
            write!(f, "| ")?;
            for j in 0..c_cols {
                write!(f, "{} ", if self.c_bit(row, j) { "1" } else { "0" })?;
            }
        }
        Ok(())
    }
}

/// Given two block-pairs encoding two vectors of Pauli operators, A and B,
/// and the block-pair encoding a vector of phases,
/// updates these phases entry-wise respective to the effect of multiplying A with B.
///
/// E.g. for some bit-entry in the blocks, if x1=1, z1=0 then the A=X and if x2=1 and z2=1 then B=Y.
/// So we have XY = +iZ, so the phase is updated by this +i part.
///
/// These phases are encoded with phase = 2*phase_bit2 + phase_bit1.
/// Since i^phase works modulo 4, we can just use two bits and let additions/subtractions wrap around.
#[inline]
fn apply_phase_shift(
    x1: BitBlock,
    z1: BitBlock,
    x2: BitBlock,
    z2: BitBlock,
    phase_bit1: &mut BitBlock,
    phase_bit2: &mut BitBlock,
) {
    let x1z2 = x1 & z2;
    let ac = x1z2 ^ (z1 & x2);
    let neg = (x1 ^ z1 ^ x2 ^ z2) ^ x1z2;
    *phase_bit2 ^= ac & (*phase_bit1 ^ neg);
    *phase_bit1 ^= ac;
}
/// This is the less clever version of [`apply_phase_shift`],
/// used only in testing to validate the more optimized version.
#[cfg(test)]
fn apply_phase_shift_reference(
    x1: BitBlock,
    z1: BitBlock,
    x2: BitBlock,
    z2: BitBlock,
    phase_bit1: &mut BitBlock,
    phase_bit2: &mut BitBlock,
) {
    fn x(x: BitBlock, z: BitBlock) -> BitBlock {
        x & !z
    }
    fn z(x: BitBlock, z: BitBlock) -> BitBlock {
        !x & z
    }
    fn y(x: BitBlock, z: BitBlock) -> BitBlock {
        x & z
    }

    // XY = +iZ
    // YZ = +iX
    // ZX = +iY
    let add = (x(x1, z1) & y(x2, z2)) | (y(x1, z1) & z(x2, z2)) | (z(x1, z1) & x(x2, z2));
    *phase_bit2 ^= add & *phase_bit1;
    *phase_bit1 ^= add;

    // YX = -iZ
    // ZY = -iX
    // XZ = -iY
    let sub = (y(x1, z1) & x(x2, z2)) | (z(x1, z1) & y(x2, z2)) | (x(x1, z1) & z(x2, z2));
    *phase_bit2 ^= sub & !*phase_bit1;
    *phase_bit1 ^= sub;
}

/// Get the index of the i'th block of the j'th column.
#[inline]
fn column_block_index(n: usize, i: usize, j: usize) -> usize {
    debug_assert!(i < column_block_length(n));
    j * column_block_length(n) + i
}
/// Get the index of the i'th block of the column representing the x part of the q'th tensor element.
#[inline]
fn x_column_block_index(n: usize, i: usize, q: usize) -> usize {
    debug_assert!(q < n);
    column_block_index(n, i, 2 * q)
}
/// Get the index of the i'th block of the column representing the z part of the q'th tensor element.
#[inline]
fn z_column_block_index(n: usize, i: usize, q: usize) -> usize {
    debug_assert!(q < n);
    column_block_index(n, i, 2 * q + 1)
}
/// Get the index of the i'th block of the r column.
#[inline]
fn r_column_block_index(n: usize, i: usize) -> usize {
    column_block_index(n, i, n + n)
}
/// Get the index of the i'th block of the j'th c column.
#[inline]
fn c_column_block_index(n: usize, i: usize, j: usize) -> usize {
    column_block_index(n, i, n + n + 1 + j)
}

/// Get the block-length of the columns in the tableau.
#[inline]
fn column_block_length(n: usize) -> usize {
    // Make room for the auxiliary row.
    (n + 1).div_ceil(BLOCK_SIZE)
}
/// Get the block-length of the tableau.
#[inline]
fn tableau_block_length(n: usize, c_cols: usize) -> usize {
    column_block_length(n) * (n + n + 1 + c_cols)
}

#[cfg(test)]
mod test {
    use crate::BitString;
    use rand::rngs::Xoshiro128PlusPlus;
    use rand::{RngExt, SeedableRng};

    use super::*;

    #[test]
    fn test_max_capacity_log2() {
        // 1 block per column, with 2 * 10 + 1 + 64 columns.
        let tableau_bytes = 8 * (21 + u64::from(usize::BITS));
        assert_eq!(ExtendedTableau::max_capacity_log2(10, 0), 0);
        assert_eq!(
            ExtendedTableau::max_capacity_log2(10, tableau_bytes + 16 * 1024 - 1),
            9
        );
        assert_eq!(
            ExtendedTableau::max_capacity_log2(10, tableau_bytes + 16 * 1024),
            10
        );
    }

    #[test]
    fn zero() {
        let w1 = BitString::from_u8_ltr(0b0000_0000);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let mut g = ExtendedTableau::zero(8, 0);
            let result = g.coeff_ratio(&w1.slice(), &w2.slice(), 0);

            let expected = match i {
                0b0000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    #[test]
    fn imaginary() {
        let w1 = BitString::from_u8_ltr(0b0000_0000);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let mut g = ExtendedTableau::zero(8, 0);
            g.apply_h_gate(0);
            g.apply_s_gate(0);
            let result = g.coeff_ratio(&w1.slice(), &w2.slice(), 0);

            let expected = match i {
                0b0000_0000 => Complex::ONE,
                0b1000_0000 => Complex::I,
                _ => Complex::ZERO,
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    #[test]
    fn negative_imaginary() {
        let w1 = BitString::from_u8_ltr(0b1000_0000);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let mut g = ExtendedTableau::zero(8, 0);
            g.apply_h_gate(0);
            g.apply_s_gate(0);
            let result = g.coeff_ratio(&w1.slice(), &w2.slice(), 0);

            let expected = match i {
                0b0000_0000 => -Complex::I,
                0b1000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    #[test]
    fn flipped() {
        let w1 = BitString::from_u8_ltr(0b1000_0000);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let mut g = ExtendedTableau::zero(8, 0);
            g.apply_h_gate(0);
            g.apply_s_gate(0);
            g.apply_s_gate(0);
            g.apply_h_gate(0);
            let result = g.coeff_ratio(&w1.slice(), &w2.slice(), 0);

            let expected = match i {
                0b1000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    #[test]
    fn bell_state() {
        let w1 = BitString::from_u8_ltr(0b1100_0000);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let mut g = ExtendedTableau::zero(8, 0);
            g.apply_h_gate(0);
            g.apply_cnot_gate(0, 1);
            let result = g.coeff_ratio(&w1.slice(), &w2.slice(), 0);

            let expected = match i {
                0b0000_0000 | 0b1100_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    #[test]
    fn larger_circuit() {
        let w1 = BitString::from_u8_ltr(0b1000_0000);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let mut g = ExtendedTableau::zero(8, 0);
            g.apply_h_gate(0);
            g.apply_h_gate(1);
            g.apply_s_gate(2);
            g.apply_h_gate(3);
            g.apply_s_gate(1);
            g.apply_s_gate(0);
            g.apply_cnot_gate(2, 3);
            g.apply_s_gate(1);
            g.apply_h_gate(0);
            g.apply_s_gate(3);
            g.apply_cnot_gate(1, 0);
            g.apply_s_gate(3);
            g.apply_h_gate(1);
            g.apply_s_gate(3);
            g.apply_s_gate(1);
            g.apply_s_gate(3);
            g.apply_h_gate(1);
            g.apply_cnot_gate(3, 2);
            g.apply_h_gate(1);
            g.apply_cnot_gate(3, 1);
            let result = g.coeff_ratio(&w1.slice(), &w2.slice(), 0);

            let expected = match i {
                0b0000_0000 | 0b0100_0000 | 0b1100_0000 | 0b0011_0000 | 0b0111_0000
                | 0b1011_0000 => -Complex::ONE,
                0b1000_0000 | 0b1111_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    #[test]
    fn bitflip_ratio() {
        let w1 = BitStringArray::from_u8s_ltr(&[0b1000_0000]);
        let mut g = ExtendedTableau::zero(8, 0);
        g.apply_h_gate(0);
        g.apply_h_gate(1);
        g.apply_s_gate(2);
        g.apply_h_gate(3);
        g.apply_s_gate(1);
        g.apply_s_gate(0);
        g.apply_cnot_gate(2, 3);
        g.apply_s_gate(1);
        g.apply_h_gate(0);
        g.apply_s_gate(3);
        g.apply_cnot_gate(1, 0);
        g.apply_s_gate(3);
        g.apply_h_gate(1);
        g.apply_s_gate(3);
        g.apply_s_gate(1);
        g.apply_s_gate(3);
        g.apply_h_gate(1);
        g.apply_cnot_gate(3, 2);
        g.apply_h_gate(1);
        g.apply_cnot_gate(3, 1);

        assert_eq!(
            g.coeff_ratios_flipped_bit(&w1, 0),
            (Complex::ONE, vec![true])
        );
        assert_eq!(
            g.coeff_ratios_flipped_bit(&w1, 1),
            (Complex::ONE, vec![true])
        );
        assert_eq!(g.coeff_ratios_flipped_bit(&w1, 2), (Complex::ZERO, vec![]));
    }

    #[test]
    fn repeated_reading() {
        let mut g = ExtendedTableau::zero(8, 0);
        g.apply_h_gate(0);
        g.apply_h_gate(1);
        g.apply_s_gate(2);
        g.apply_h_gate(3);
        g.apply_s_gate(1);
        g.apply_s_gate(0);
        g.apply_cnot_gate(2, 3);
        g.apply_s_gate(1);
        g.apply_h_gate(0);
        g.apply_s_gate(3);
        g.apply_cnot_gate(1, 0);
        g.apply_s_gate(3);
        g.apply_h_gate(1);
        g.apply_s_gate(3);
        g.apply_s_gate(1);
        g.apply_s_gate(3);
        g.apply_h_gate(1);
        g.apply_cnot_gate(3, 2);
        g.apply_h_gate(1);
        g.apply_cnot_gate(3, 1);

        let w1 = BitStringArray::from_u8s_ltr(&[0b1000_0000]);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let result = g.coeff_ratios(&w1, &w2.slice());

            let expected = match i {
                0b0000_0000 | 0b0100_0000 | 0b1100_0000 | 0b0011_0000 | 0b0111_0000
                | 0b1011_0000 => -Complex::ONE,
                0b1000_0000 | 0b1111_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_eq!(result[0], expected, "{i:008b}");
        }
    }

    #[test]
    fn fork_apply_z_gate() {
        let mut g = ExtendedTableau::zero(8, 1);
        g.apply_h_gate(0);
        g.fork_apply_z_gate(0);

        let w1 = BitStringArray::from_u8s_ltr(&[0b0000_0000, 0b1000_0000]);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let result = g.coeff_ratios(&w1, &w2.slice());

            let expected = match i {
                0b0000_0000 => [Complex::ONE, -Complex::ONE],
                0b1000_0000 => [Complex::ONE, Complex::ONE],
                _ => [Complex::ZERO, Complex::ZERO],
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    #[test]
    fn large_tableau() {
        let mut g = ExtendedTableau::zero(300, 3);
        g.apply_h_gate(1);
        g.fork_apply_z_gate(1);
        g.apply_h_gate(78);
        g.fork_apply_z_gate(78);
        g.apply_h_gate(123);
        g.fork_apply_z_gate(123);

        let w1 = BitStringArray::new(300, 8);
        let mut w2 = BitString::zero(300);
        assert_eq!(g.coeff_ratios(&w1, &w2.slice()), [Complex::ONE; 8]);
        w2.set(1);
        assert_eq!(
            g.coeff_ratios(&w1, &w2.slice()),
            [
                Complex::ONE,
                -Complex::ONE,
                Complex::ONE,
                -Complex::ONE,
                Complex::ONE,
                -Complex::ONE,
                Complex::ONE,
                -Complex::ONE,
            ]
        );
        w2.set(78);
        assert_eq!(
            g.coeff_ratios(&w1, &w2.slice()),
            [
                Complex::ONE,
                -Complex::ONE,
                -Complex::ONE,
                Complex::ONE,
                Complex::ONE,
                -Complex::ONE,
                -Complex::ONE,
                Complex::ONE,
            ]
        );
        w2.set(123);
        assert_eq!(
            g.coeff_ratios(&w1, &w2.slice()),
            [
                Complex::ONE,
                -Complex::ONE,
                -Complex::ONE,
                Complex::ONE,
                -Complex::ONE,
                Complex::ONE,
                Complex::ONE,
                -Complex::ONE,
            ]
        );
        w2.unset(1);
        assert_eq!(
            g.coeff_ratios(&w1, &w2.slice()),
            [
                Complex::ONE,
                Complex::ONE,
                -Complex::ONE,
                -Complex::ONE,
                -Complex::ONE,
                -Complex::ONE,
                Complex::ONE,
                Complex::ONE,
            ]
        );
        w2.set(42);
        assert_eq!(g.coeff_ratios(&w1, &w2.slice()), [Complex::ZERO; 8]);
    }

    #[test]
    fn linear_cluster_state() {
        let mut g = ExtendedTableau::zero(8, 0);
        for q in 0..8 {
            g.apply_h_gate(q);
        }
        for q in 0..7 {
            g.apply_cz_gate(q, q + 1);
        }

        let w1 = BitString::from_u8_ltr(0b0000_0000);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let result = g.coeff_ratio(&w1.slice(), &w2.slice(), 0);

            let adjacent_pairs = (0..7).filter(|&q| w2.get(q) && w2.get(q + 1)).count();
            let expected = if adjacent_pairs % 2 == 0 {
                Complex::ONE
            } else {
                -Complex::ONE
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    /// This test is here to ensure that coeff_ratio correctly handles phase shifts
    /// resulting from row multiplication between rows across different BitBlocks.
    #[test]
    fn multi_block_phase() {
        let mut g = ExtendedTableau::zero(70, 0);
        for q in 0..70 {
            g.apply_h_gate(q);
        }
        g.apply_cz_gate(0, 64);
        g.apply_cz_gate(0, 69);

        let w1 = BitString::zero(70);
        let mut w2 = BitString::zero(70);
        assert_eq!(g.coeff_ratio(&w1.slice(), &w2.slice(), 0), Complex::ONE);
        w2.set(0);
        assert_eq!(g.coeff_ratio(&w1.slice(), &w2.slice(), 0), Complex::ONE);
        w2.set(64); // Edge 0-64.
        assert_eq!(g.coeff_ratio(&w1.slice(), &w2.slice(), 0), -Complex::ONE);
        w2.set(69); // Edges 0-64 and 0-69: this is the case that needs the cross-block phase.
        assert_eq!(g.coeff_ratio(&w1.slice(), &w2.slice(), 0), Complex::ONE);
        w2.unset(64); // Edge 0-69.
        assert_eq!(g.coeff_ratio(&w1.slice(), &w2.slice(), 0), -Complex::ONE);
        w2.unset(0); // No edges.
        assert_eq!(g.coeff_ratio(&w1.slice(), &w2.slice(), 0), Complex::ONE);
    }

    #[test]
    fn coeff_ratio_forked() {
        let mut g = ExtendedTableau::zero(8, 1);
        g.apply_h_gate(0);
        g.fork_apply_z_gate(0);

        let w1 = BitString::from_u8_ltr(0b0000_0000);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let result = [
                g.coeff_ratio(&w1.slice(), &w2.slice(), 0),
                g.coeff_ratio(&w1.slice(), &w2.slice(), 1),
            ];

            let expected = match i {
                0b0000_0000 => [Complex::ONE, Complex::ONE],
                0b1000_0000 => [Complex::ONE, -Complex::ONE],
                _ => [Complex::ZERO, Complex::ZERO],
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    #[test]
    fn coeff_ratio_forked_imaginary() {
        let mut g = ExtendedTableau::zero(8, 1);
        g.apply_h_gate(0);
        g.apply_s_gate(0);
        g.fork_apply_z_gate(0);

        let w1 = BitString::from_u8_ltr(0b0000_0000);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let result = [
                g.coeff_ratio(&w1.slice(), &w2.slice(), 0),
                g.coeff_ratio(&w1.slice(), &w2.slice(), 1),
            ];

            let expected = match i {
                0b0000_0000 => [Complex::ONE, Complex::ONE],
                0b1000_0000 => [Complex::I, -Complex::I],
                _ => [Complex::ZERO, Complex::ZERO],
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    #[test]
    fn coeff_ratios_bell_states() {
        let mut g = ExtendedTableau::zero(8, 1);
        g.apply_h_gate(0);
        g.apply_cnot_gate(0, 1);
        g.fork_apply_z_gate(0);

        let w1 = BitStringArray::from_u8s_ltr(&[0b1100_0000, 0b0000_0000]);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let result = g.coeff_ratios(&w1, &w2.slice());

            let expected = match i {
                0b0000_0000 => [Complex::ONE, Complex::ONE],
                0b1100_0000 => [Complex::ONE, -Complex::ONE],
                _ => [Complex::ZERO, Complex::ZERO],
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    #[test]
    fn coeff_ratios_repeated_w1s() {
        let mut g = ExtendedTableau::zero(8, 2);
        g.apply_h_gate(0);
        g.apply_h_gate(1);
        g.fork_apply_z_gate(0);
        g.fork_apply_z_gate(1);

        let w1 =
            BitStringArray::from_u8s_ltr(&[0b0000_0000, 0b0000_0000, 0b1100_0000, 0b1100_0000]);
        for i in 0b0000_0000..=0b1111_1111 {
            let w2 = BitString::from_u8_ltr(i);

            let result = g.coeff_ratios(&w1, &w2.slice());

            let expected = match i {
                0b0000_0000 => [Complex::ONE, Complex::ONE, -Complex::ONE, Complex::ONE],
                0b1000_0000 => [Complex::ONE, -Complex::ONE, -Complex::ONE, -Complex::ONE],
                0b0100_0000 => [Complex::ONE, Complex::ONE, Complex::ONE, -Complex::ONE],
                0b1100_0000 => [Complex::ONE, -Complex::ONE, Complex::ONE, Complex::ONE],
                _ => [Complex::ZERO; 4],
            };
            assert_eq!(result, expected, "{i:008b}");
        }
    }

    #[test]
    fn compare_apply_phase_shift_reference() {
        let mut rng = Xoshiro128PlusPlus::seed_from_u64(1234);
        for _ in 0..2u64.pow(16) {
            let x1: BitBlock = rng.random();
            let z1: BitBlock = rng.random();
            let x2: BitBlock = rng.random();
            let z2: BitBlock = rng.random();
            let p1: BitBlock = rng.random();
            let p2: BitBlock = rng.random();
            let (mut p1a, mut p2a) = (p1, p2);
            let (mut p1b, mut p2b) = (p1, p2);
            apply_phase_shift(x1, z1, x2, z2, &mut p1a, &mut p2a);
            apply_phase_shift_reference(x1, z1, x2, z2, &mut p1b, &mut p2b);
            assert_eq!((p1a, p2a), (p1b, p2b));
        }
    }

    #[test]
    fn compare_stabilizer_matrix_entry_reference() {
        let rng = &mut Xoshiro128PlusPlus::seed_from_u64(1234);
        let tableau = ExtendedTableau::random(8, 3, rng);
        for _ in 0..2u64.pow(16) {
            let s = rng.random_range(0..8);
            let row = rng.random_range(0..8);
            let w1 = BitString::random(8, rng);
            let w2 = BitString::random(8, rng);
            assert_eq!(
                tableau.stabilizer_matrix_entry(row, &w1.slice(), &w2.slice(), s),
                tableau.stabilizer_matrix_entry_reference(row, &w1.slice(), &w2.slice(), s),
            );
        }
    }
}
