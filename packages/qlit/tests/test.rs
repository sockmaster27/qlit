use std::f64::consts::{FRAC_1_SQRT_2, PI};

use num_complex::Complex;
use qlit::{BitString, Circuit, CircuitCreationError, Config, Gate::*, MaxThreads};

const DELTA: f64 = 1e-6;
const ABS_DELTA: f64 = 1e-12;

mod bitstring {
    use super::*;

    #[test]
    fn bitstring_zero() {
        let b = BitString::zero(20);
        assert_eq!(b.len(), 20);
        assert_eq!(b.iter().collect::<Vec<_>>(), vec![false; 20]);
    }

    #[test]
    fn bitstring_from_u8_ltr() {
        let b = BitString::from_u8_ltr(0b011_01001);
        assert_eq!(b.len(), 8);
        assert_eq!(
            b.iter().collect::<Vec<_>>(),
            vec![false, true, true, false, true, false, false, true]
        );
    }
    #[test]
    fn bitstring_from_u16_ltr() {
        let b = BitString::from_u16_ltr(0b0110_1001_0110_1001);
        assert_eq!(b.len(), 16);
        assert_eq!(
            b.iter().collect::<Vec<_>>(),
            vec![
                false, true, true, false, true, false, false, true, false, true, true, false, true,
                false, false, true,
            ]
        );
    }
    #[test]
    fn bitstring_from_u32_ltr() {
        let b = BitString::from_u32_ltr(0b0110_1001_0110_1001_0110_1001_0110_1001);
        assert_eq!(b.len(), 32);
        assert_eq!(
            b.iter().collect::<Vec<_>>(),
            vec![
                false, true, true, false, true, false, false, true, false, true, true, false, true,
                false, false, true, false, true, true, false, true, false, false, true, false,
                true, true, false, true, false, false, true,
            ]
        );
    }
    #[test]
    fn bitstring_from_u64_ltr() {
        let b = BitString::from_u64_ltr(
            0b0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001,
        );
        assert_eq!(b.len(), 64);
        assert_eq!(
            b.iter().collect::<Vec<_>>(),
            vec![
                false, true, true, false, true, false, false, true, false, true, true, false, true,
                false, false, true, false, true, true, false, true, false, false, true, false,
                true, true, false, true, false, false, true, false, true, true, false, true, false,
                false, true, false, true, true, false, true, false, false, true, false, true, true,
                false, true, false, false, true, false, true, true, false, true, false, false,
                true,
            ]
        );
    }
    #[test]
    fn bitstring_from_u128_ltr() {
        let b = BitString::from_u128_ltr(
            0b0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001,
        );
        assert_eq!(b.len(), 128);
        assert_eq!(
            b.iter().collect::<Vec<_>>(),
            vec![
                false, true, true, false, true, false, false, true, false, true, true, false, true,
                false, false, true, false, true, true, false, true, false, false, true, false,
                true, true, false, true, false, false, true, false, true, true, false, true, false,
                false, true, false, true, true, false, true, false, false, true, false, true, true,
                false, true, false, false, true, false, true, true, false, true, false, false,
                true, false, true, true, false, true, false, false, true, false, true, true, false,
                true, false, false, true, false, true, true, false, true, false, false, true,
                false, true, true, false, true, false, false, true, false, true, true, false, true,
                false, false, true, false, true, true, false, true, false, false, true, false,
                true, true, false, true, false, false, true, false, true, true, false, true, false,
                false, true,
            ]
        );
    }

    #[test]
    fn bitstring_into_iter() {
        let b = BitString::from_u128_ltr(
            0b0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001_0110_1001,
        );
        assert_eq!(b.len(), 128);
        assert_eq!(
            b.into_iter().collect::<Vec<_>>(),
            vec![
                false, true, true, false, true, false, false, true, false, true, true, false, true,
                false, false, true, false, true, true, false, true, false, false, true, false,
                true, true, false, true, false, false, true, false, true, true, false, true, false,
                false, true, false, true, true, false, true, false, false, true, false, true, true,
                false, true, false, false, true, false, true, true, false, true, false, false,
                true, false, true, true, false, true, false, false, true, false, true, true, false,
                true, false, false, true, false, true, true, false, true, false, false, true,
                false, true, true, false, true, false, false, true, false, true, true, false, true,
                false, false, true, false, true, true, false, true, false, false, true, false,
                true, true, false, true, false, false, true, false, true, true, false, true, false,
                false, true,
            ]
        );
    }

    #[test]
    fn bitstring_from_iter() {
        let v: Vec<bool> = (0..29).map(|i| i % 3 == 0).collect();
        let b: BitString = v.iter().collect();
        assert_eq!(b.len(), v.len());
        assert_eq!(b.iter().collect::<Vec<_>>(), v);
        let all_true: BitString = std::iter::repeat_n(true, 8).chain([false; 4]).collect();
        assert!(!all_true.get(8));
    }

    #[test]
    fn bitstring_from_bool_vec() {
        let v = vec![
            false, true, true, false, true, false, false, true, false, false,
        ];
        let b: BitString = From::from(&v);
        assert_eq!(b.len(), 10);
        assert_eq!(b.iter().collect::<Vec<_>>(), v);
    }

    #[test]
    fn bitstring_get1() {
        let b = BitString::from_u32_ltr(0b0000_0000_0000_0000_0100_0000_0000_0000);
        assert_eq!(b.get(17), true);
    }
    #[test]
    fn bitstring_get2() {
        let b = BitString::from_u32_ltr(0b0000_0000_0000_0000_0100_0000_0000_0000);
        assert_eq!(b.get(16), false);
    }
    #[test]
    fn bitstring_get3() {
        let b = BitString::zero(13);
        assert_eq!(b.get(12), false);
    }
    #[test]
    #[should_panic = "index out of bounds: the len is 13 but the index is 13"]
    fn bitstring_get4() {
        let b = BitString::zero(13);
        b.get(13);
    }

    #[test]
    fn bitstring_set1() {
        let mut b = BitString::from([false; 33]);
        b.set(32);
        assert_eq!(b.get(32), true);
    }
    #[test]
    fn bitstring_set2() {
        let mut b = BitString::from([true; 33]);
        b.set(32);
        assert_eq!(b.get(32), true);
    }
    #[test]
    #[should_panic = "index out of bounds: the len is 33 but the index is 33"]
    fn bitstring_set3() {
        let mut b = BitString::from([true; 33]);
        b.set(33);
    }

    #[test]
    fn bitstring_unset1() {
        let mut b = BitString::from([true; 33]);
        b.unset(7);
        assert_eq!(b.get(7), false);
    }
    #[test]
    fn bitstring_unset2() {
        let mut b = BitString::from([false; 33]);
        b.unset(7);
        assert_eq!(b.get(7), false);
    }
    #[test]
    #[should_panic = "index out of bounds: the len is 33 but the index is 33"]
    fn bitstring_unset3() {
        let mut b = BitString::from([false; 33]);
        b.unset(33);
    }
}

mod circuit {

    use super::*;

    #[test]
    fn invalid_qubit_index() {
        assert_eq!(
            Circuit::new(8, [X(165)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [X(8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [Y(8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [Z(8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [H(8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [S(8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [Sdg(8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [T(8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [Tdg(8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [Rx(1.0, 8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [Ry(1.0, 8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [Rz(1.0, 8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [U(1.0, 1.0, 1.0, 8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [Cnot(8, 4)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [Cnot(4, 8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [Cz(8, 4)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [Cz(4, 8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 0,
                qubits: 8
            })
        );
        assert_eq!(
            Circuit::new(8, [H(0), Cnot(0, 1), X(8)]),
            Err(CircuitCreationError::InvalidQubitIndex {
                index: 2,
                qubits: 8
            })
        );
    }

    #[test]
    fn invalid_parameter() {
        assert_eq!(
            Circuit::new(8, [Rx(f64::NAN, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [Rx(f64::INFINITY, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [Rx(f64::NEG_INFINITY, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [Ry(f64::NAN, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [Ry(f64::INFINITY, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [Ry(f64::NEG_INFINITY, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [Rz(f64::NAN, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [Rz(f64::INFINITY, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [Rz(f64::NEG_INFINITY, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [U(f64::NAN, 0.0, 0.0, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [U(f64::INFINITY, 0.0, 0.0, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [U(f64::NEG_INFINITY, 0.0, 0.0, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [U(0.0, f64::NAN, 0.0, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [U(0.0, f64::INFINITY, 0.0, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [U(0.0, f64::NEG_INFINITY, 0.0, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [U(0.0, 0.0, f64::NAN, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [U(0.0, 0.0, f64::INFINITY, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [U(0.0, 0.0, f64::NEG_INFINITY, 4)]),
            Err(CircuitCreationError::InvalidParameter { index: 0 })
        );
        assert_eq!(
            Circuit::new(8, [H(0), Rz(1.0, 0), Rx(f64::NAN, 0)]),
            Err(CircuitCreationError::InvalidParameter { index: 2 })
        );
    }
}

mod cpu {
    use qlit::simulate_circuit;

    use super::*;

    #[test]
    #[should_panic]
    fn mismatched_qubit_number() {
        let circuit = Circuit::new(8, []).unwrap();
        let w = BitString::zero(9);
        simulate_circuit(&w, &circuit, &Config::default());
    }

    #[test]
    fn zero() {
        let circuit = Circuit::new(8, []).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn x_gate() {
        let circuit = Circuit::new(8, [X(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b1000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn y_gate() {
        let circuit = Circuit::new(8, [Y(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b1000_0000 => Complex::I,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn imaginary() {
        let circuit = Circuit::new(8, [H(0), S(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE / 2_f64.sqrt(),
                0b1000_0000 => Complex::I / 2_f64.sqrt(),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn flipped() {
        let circuit = Circuit::new(8, [H(0), S(0), S(0), H(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b1000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn bell_state() {
        let circuit = Circuit::new(8, [H(0), Cnot(0, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b1100_0000 => Complex::ONE / 2_f64.sqrt(),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn larger_clifford_circuit() {
        let circuit = Circuit::new(
            8,
            [
                H(0),
                H(1),
                S(2),
                H(3),
                S(1),
                S(0),
                Cnot(2, 3),
                S(1),
                H(0),
                S(3),
                Cnot(1, 0),
                S(3),
                H(1),
                S(3),
                S(1),
                S(3),
                H(1),
                Cnot(3, 2),
                H(1),
                Cnot(3, 1),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b0100_0000 | 0b1100_0000 | 0b0011_0000 | 0b0111_0000
                | 0b1011_0000 => Complex::I / 8_f64.sqrt(),
                0b1000_0000 | 0b1111_0000 => -Complex::I / 8_f64.sqrt(),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn only_t_gates() {
        let circuit = Circuit::new(8, [T(0); 5]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn only_tdg_gates() {
        let circuit = Circuit::new(8, [Tdg(0); 5]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn rx_gates() {
        let (theta, phi) = (1.0, 2.5);
        let circuit = Circuit::new(8, [Rx(theta, 0), H(1), Rx(phi, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            // |+> is an eigenstate of Rx, so qubit 1 only picks up a phase
            let amplitude = 0.5_f64.sqrt();
            let expected = match i {
                0b0000_0000 | 0b0100_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).cos(), -phi / 2.0)
                }
                0b1000_0000 | 0b1100_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).sin(), -phi / 2.0 - PI / 2.0)
                }
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn ry_gates() {
        let (theta, phi) = (1.0, 2.5);
        let circuit = Circuit::new(8, [Ry(theta, 0), H(1), Ry(phi, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let amplitude = 0.5_f64.sqrt();
            let (c0, s0) = ((theta / 2.0).cos(), (theta / 2.0).sin());
            let (c1, s1) = ((phi / 2.0).cos(), (phi / 2.0).sin());
            let expected = match i {
                0b0000_0000 => Complex::ONE * amplitude * c0 * (c1 - s1),
                0b0100_0000 => Complex::ONE * amplitude * c0 * (c1 + s1),
                0b1000_0000 => Complex::ONE * amplitude * s0 * (c1 - s1),
                0b1100_0000 => Complex::ONE * amplitude * s0 * (c1 + s1),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn rz_gates() {
        let (theta, phi) = (1.0, 2.5);
        let circuit = Circuit::new(8, [H(0), Rz(theta, 0), H(0), H(1), Rz(phi, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let amplitude = 0.5_f64.sqrt();
            let expected = match i {
                0b0000_0000 => Complex::from_polar(amplitude * (theta / 2.0).cos(), -phi / 2.0),
                0b0100_0000 => Complex::from_polar(amplitude * (theta / 2.0).cos(), phi / 2.0),
                0b1000_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).sin(), -phi / 2.0 - PI / 2.0)
                }
                0b1100_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).sin(), phi / 2.0 - PI / 2.0)
                }
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    /// Rx(π) = -iX, Ry(π) = -iY and Rz(π) = -iZ.
    #[test]
    fn rotations_by_pi() {
        let circuit = Circuit::new(8, [Rx(PI, 0), Ry(PI, 1), H(2), Rz(PI, 2)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b1100_0000 => Complex {
                    re: -0.5_f64.sqrt(),
                    im: 0.0,
                },
                0b1110_0000 => Complex {
                    re: 0.5_f64.sqrt(),
                    im: 0.0,
                },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn mixed_rotations() {
        let (theta, alpha, beta) = (0.8, 0.5, 1.0);
        let circuit = Circuit::new(
            8,
            [
                H(0),
                Cnot(0, 1),
                Rz(theta, 0),
                Rz(theta, 1),
                Ry(alpha, 2),
                Ry(beta, 2),
                Rx(alpha, 3),
                Rx(beta, 3),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            // Rotations about the same axis add up
            let amplitude = 0.5_f64.sqrt();
            let (c, s) = (((alpha + beta) / 2.0).cos(), ((alpha + beta) / 2.0).sin());
            let bell = match i & 0b1100_0000 {
                0b0000_0000 => Complex::from_polar(amplitude, -theta),
                0b1100_0000 => Complex::from_polar(amplitude, theta),
                _ => Complex::ZERO,
            };
            let ry = if i & 0b0010_0000 == 0 { c } else { s };
            let rx = if i & 0b0001_0000 == 0 {
                Complex::ONE * c
            } else {
                -Complex::I * s
            };
            let expected = match i & 0b0000_1111 {
                0b0000 => bell * ry * rx,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn smaller_circuit_1() {
        let circuit = Circuit::new(8, [T(0), H(1), H(2), Cnot(1, 0), Cnot(2, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b1100_0000 | 0b1010_0000 | 0b0110_0000 => {
                    Complex { re: 0.5, im: 0.0 }
                }
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn smaller_circuit_2() {
        let circuit = Circuit::new(8, [H(0), H(1), Cnot(1, 0), T(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b0100_0000 => Complex { re: 0.5, im: 0.0 },
                0b1000_0000 | 0b1100_0000 => Complex {
                    re: 0.125_f64.sqrt(),
                    im: 0.125_f64.sqrt(),
                },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn larger_circuit_1() {
        let circuit = Circuit::new(
            8,
            [
                T(0),
                H(1),
                S(1),
                H(3),
                H(0),
                S(0),
                S(1),
                S(2),
                T(1),
                H(0),
                Cnot(1, 0),
                T(0),
                S(3),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b1101_0000 => Complex { re: 0.25, im: 0.25 },
                0b1000_0000 => Complex {
                    re: 0.125_f64.sqrt(),
                    im: 0.0,
                },
                0b0100_0000 => Complex {
                    re: -0.125_f64.sqrt(),
                    im: 0.0,
                },
                0b1100_0000 => Complex {
                    re: 0.25,
                    im: -0.25,
                },
                0b0001_0000 => Complex {
                    re: -0.25,
                    im: 0.25,
                },
                0b1001_0000 => Complex {
                    re: 0.0,
                    im: 0.125_f64.sqrt(),
                },
                0b0101_0000 => Complex {
                    re: 0.0,
                    im: -0.125_f64.sqrt(),
                },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn larger_circuit_2() {
        let circuit = Circuit::new(
            8,
            [
                Tdg(0),
                H(2),
                H(1),
                Y(2),
                Cnot(1, 0),
                T(0),
                Tdg(0),
                Cnot(2, 1),
                Sdg(1),
                S(2),
                X(0),
                S(0),
                Y(0),
                T(1),
                Tdg(2),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex { re: 0.0, im: -0.5 },
                0b1100_0000 => Complex {
                    re: 2_f64.sqrt() / 4.0,
                    im: -2_f64.sqrt() / 4.0,
                },
                0b1010_0000 => Complex {
                    re: -2_f64.sqrt() / 4.0,
                    im: -2_f64.sqrt() / 4.0,
                },
                0b0110_0000 => Complex { re: 0.0, im: 0.5 },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn linear_cluster_state() {
        let circuit = Circuit::new(8, (0..8).map(H).chain((0..7).map(|q| Cz(q, q + 1)))).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let adjacent_pairs = (0..7).filter(|&q| w.get(q) && w.get(q + 1)).count();
            let expected = match adjacent_pairs % 2 {
                0 => Complex::ONE / 16.0,
                _ => -Complex::ONE / 16.0,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    /// Phase shifts from row multiplication between rows across different bit blocks.
    #[test]
    fn multi_block_phase() {
        let circuit = Circuit::new(70, (0..70).map(H).chain([Cz(0, 64), Cz(0, 69)])).unwrap();

        let amplitude = 2_f64.powi(-35);
        let cases: [(&[usize], Complex<f64>); 7] = [
            (&[], Complex::ONE * amplitude),
            (&[0], Complex::ONE * amplitude),
            (&[64], Complex::ONE * amplitude),
            (&[0, 64], -Complex::ONE * amplitude), // Edge 0-64
            (&[0, 69], -Complex::ONE * amplitude), // Edge 0-69
            (&[0, 64, 69], Complex::ONE * amplitude), // Edges 0-64 and 0-69
            (&[1, 2, 3], Complex::ONE * amplitude),
        ];
        for (set_bits, expected) in cases {
            let mut w = BitString::zero(70);
            for &b in set_bits {
                w.set(b);
            }

            let result = simulate_circuit(&w, &circuit, &Config::default());

            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn large_tableau() {
        let circuit = Circuit::new(300, [H(1), T(1), H(78), T(78), H(123), T(123)]).unwrap();

        let amplitude = 2_f64.powf(-1.5);
        let cases: [(&[usize], Complex<f64>); 6] = [
            (&[], Complex::from_polar(amplitude, 0.0)),
            (&[1], Complex::from_polar(amplitude, PI / 4.0)),
            (&[1, 78], Complex::from_polar(amplitude, 2.0 * PI / 4.0)),
            (
                &[1, 78, 123],
                Complex::from_polar(amplitude, 3.0 * PI / 4.0),
            ),
            (&[42], Complex::ZERO),
            (&[1, 42], Complex::ZERO),
        ];
        for (set_bits, expected) in cases {
            let mut w = BitString::zero(300);
            for &b in set_bits {
                w.set(b);
            }

            let result = simulate_circuit(&w, &circuit, &Config::default());

            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn convergent_branches_with_different_basis_states() {
        let circuit =
            Circuit::new(8, [H(0), T(0), H(1), H(0), Cnot(1, 0), H(1), Z(0), Tdg(1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b0100_0000 | 0b1100_0000 => Complex { re: 0.5, im: 0.0 },
                0b1000_0000 => Complex { re: -0.5, im: 0.0 },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn config_does_not_affect_result() {
        let (w, circuit) = many_paths_circuit();
        let expected = qlit::simulate_circuit(&w, &circuit, &Config::default());
        for config in configs() {
            let result = simulate_circuit(&w, &circuit, &config);
            assert_almost_eq(result, expected, &w);
        }
    }
}

#[cfg(feature = "gpu")]
mod gpu {
    use qlit::simulate_circuit_gpu;

    use super::*;

    #[test]
    #[should_panic]
    fn mismatched_qubit_number() {
        let circuit = Circuit::new(8, []).unwrap();
        let w = BitString::zero(9);
        simulate_circuit_gpu(&w, &circuit, &Config::default());
    }

    #[test]
    fn zero() {
        let circuit = Circuit::new(8, []).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn x_gate() {
        let circuit = Circuit::new(8, [X(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b1000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn y_gate() {
        let circuit = Circuit::new(8, [Y(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b1000_0000 => Complex::I,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn imaginary() {
        let circuit = Circuit::new(8, [H(0), S(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE / 2_f64.sqrt(),
                0b1000_0000 => Complex::I / 2_f64.sqrt(),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn flipped() {
        let circuit = Circuit::new(8, [H(0), S(0), S(0), H(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b1000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn bell_state() {
        let circuit = Circuit::new(8, [H(0), Cnot(0, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b1100_0000 => Complex::ONE / 2_f64.sqrt(),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn larger_clifford_circuit() {
        let circuit = Circuit::new(
            8,
            [
                H(0),
                H(1),
                S(2),
                H(3),
                S(1),
                S(0),
                Cnot(2, 3),
                S(1),
                H(0),
                S(3),
                Cnot(1, 0),
                S(3),
                H(1),
                S(3),
                S(1),
                S(3),
                H(1),
                Cnot(3, 2),
                H(1),
                Cnot(3, 1),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b0100_0000 | 0b1100_0000 | 0b0011_0000 | 0b0111_0000
                | 0b1011_0000 => Complex::I / 8_f64.sqrt(),
                0b1000_0000 | 0b1111_0000 => -Complex::I / 8_f64.sqrt(),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn only_t_gates() {
        let circuit = Circuit::new(8, [T(0); 5]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn only_tdg_gates() {
        let circuit = Circuit::new(8, [Tdg(0); 5]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn rx_gates() {
        let (theta, phi) = (1.0, 2.5);
        let circuit = Circuit::new(8, [Rx(theta, 0), H(1), Rx(phi, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            // |+> is an eigenstate of Rx, so qubit 1 only picks up a phase
            let amplitude = 0.5_f64.sqrt();
            let expected = match i {
                0b0000_0000 | 0b0100_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).cos(), -phi / 2.0)
                }
                0b1000_0000 | 0b1100_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).sin(), -phi / 2.0 - PI / 2.0)
                }
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn ry_gates() {
        let (theta, phi) = (1.0, 2.5);
        let circuit = Circuit::new(8, [Ry(theta, 0), H(1), Ry(phi, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let amplitude = 0.5_f64.sqrt();
            let (c0, s0) = ((theta / 2.0).cos(), (theta / 2.0).sin());
            let (c1, s1) = ((phi / 2.0).cos(), (phi / 2.0).sin());
            let expected = match i {
                0b0000_0000 => Complex::ONE * amplitude * c0 * (c1 - s1),
                0b0100_0000 => Complex::ONE * amplitude * c0 * (c1 + s1),
                0b1000_0000 => Complex::ONE * amplitude * s0 * (c1 - s1),
                0b1100_0000 => Complex::ONE * amplitude * s0 * (c1 + s1),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn rz_gates() {
        let (theta, phi) = (1.0, 2.5);
        let circuit = Circuit::new(8, [H(0), Rz(theta, 0), H(0), H(1), Rz(phi, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let amplitude = 0.5_f64.sqrt();
            let expected = match i {
                0b0000_0000 => Complex::from_polar(amplitude * (theta / 2.0).cos(), -phi / 2.0),
                0b0100_0000 => Complex::from_polar(amplitude * (theta / 2.0).cos(), phi / 2.0),
                0b1000_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).sin(), -phi / 2.0 - PI / 2.0)
                }
                0b1100_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).sin(), phi / 2.0 - PI / 2.0)
                }
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    /// Rx(π) = -iX, Ry(π) = -iY and Rz(π) = -iZ.
    #[test]
    fn rotations_by_pi() {
        let circuit = Circuit::new(8, [Rx(PI, 0), Ry(PI, 1), H(2), Rz(PI, 2)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b1100_0000 => Complex {
                    re: -0.5_f64.sqrt(),
                    im: 0.0,
                },
                0b1110_0000 => Complex {
                    re: 0.5_f64.sqrt(),
                    im: 0.0,
                },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn mixed_rotations() {
        let (theta, alpha, beta) = (0.8, 0.5, 1.0);
        let circuit = Circuit::new(
            8,
            [
                H(0),
                Cnot(0, 1),
                Rz(theta, 0),
                Rz(theta, 1),
                Ry(alpha, 2),
                Ry(beta, 2),
                Rx(alpha, 3),
                Rx(beta, 3),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            // Rotations about the same axis add up
            let amplitude = 0.5_f64.sqrt();
            let (c, s) = (((alpha + beta) / 2.0).cos(), ((alpha + beta) / 2.0).sin());
            let bell = match i & 0b1100_0000 {
                0b0000_0000 => Complex::from_polar(amplitude, -theta),
                0b1100_0000 => Complex::from_polar(amplitude, theta),
                _ => Complex::ZERO,
            };
            let ry = if i & 0b0010_0000 == 0 { c } else { s };
            let rx = if i & 0b0001_0000 == 0 {
                Complex::ONE * c
            } else {
                -Complex::I * s
            };
            let expected = match i & 0b0000_1111 {
                0b0000 => bell * ry * rx,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn smaller_circuit_1() {
        let circuit = Circuit::new(8, [T(0), H(1), H(2), Cnot(1, 0), Cnot(2, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b1100_0000 | 0b1010_0000 | 0b0110_0000 => {
                    Complex { re: 0.5, im: 0.0 }
                }
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn smaller_circuit_2() {
        let circuit = Circuit::new(8, [H(0), H(1), Cnot(1, 0), T(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b0100_0000 => Complex { re: 0.5, im: 0.0 },
                0b1000_0000 | 0b1100_0000 => Complex {
                    re: 0.125_f64.sqrt(),
                    im: 0.125_f64.sqrt(),
                },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn larger_circuit_1() {
        let circuit = Circuit::new(
            8,
            [
                T(0),
                H(1),
                S(1),
                H(3),
                H(0),
                S(0),
                S(1),
                S(2),
                T(1),
                H(0),
                Cnot(1, 0),
                T(0),
                S(3),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b1101_0000 => Complex { re: 0.25, im: 0.25 },
                0b1000_0000 => Complex {
                    re: 0.125_f64.sqrt(),
                    im: 0.0,
                },
                0b0100_0000 => Complex {
                    re: -0.125_f64.sqrt(),
                    im: 0.0,
                },
                0b1100_0000 => Complex {
                    re: 0.25,
                    im: -0.25,
                },
                0b0001_0000 => Complex {
                    re: -0.25,
                    im: 0.25,
                },
                0b1001_0000 => Complex {
                    re: 0.0,
                    im: 0.125_f64.sqrt(),
                },
                0b0101_0000 => Complex {
                    re: 0.0,
                    im: -0.125_f64.sqrt(),
                },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn larger_circuit_2() {
        let circuit = Circuit::new(
            8,
            [
                Tdg(0),
                H(2),
                H(1),
                Y(2),
                Cnot(1, 0),
                T(0),
                Tdg(0),
                Cnot(2, 1),
                Sdg(1),
                S(2),
                X(0),
                S(0),
                Y(0),
                T(1),
                Tdg(2),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex { re: 0.0, im: -0.5 },
                0b1100_0000 => Complex {
                    re: 2_f64.sqrt() / 4.0,
                    im: -2_f64.sqrt() / 4.0,
                },
                0b1010_0000 => Complex {
                    re: -2_f64.sqrt() / 4.0,
                    im: -2_f64.sqrt() / 4.0,
                },
                0b0110_0000 => Complex { re: 0.0, im: 0.5 },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn linear_cluster_state() {
        let circuit = Circuit::new(8, (0..8).map(H).chain((0..7).map(|q| Cz(q, q + 1)))).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let adjacent_pairs = (0..7).filter(|&q| w.get(q) && w.get(q + 1)).count();
            let expected = match adjacent_pairs % 2 {
                0 => Complex::ONE / 16.0,
                _ => -Complex::ONE / 16.0,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    /// Phase shifts from row multiplication between rows across different bit blocks.
    #[test]
    fn multi_block_phase() {
        let circuit = Circuit::new(70, (0..70).map(H).chain([Cz(0, 64), Cz(0, 69)])).unwrap();

        let amplitude = 2_f64.powi(-35);
        let cases: [(&[usize], Complex<f64>); 7] = [
            (&[], Complex::ONE * amplitude),
            (&[0], Complex::ONE * amplitude),
            (&[64], Complex::ONE * amplitude),
            (&[0, 64], -Complex::ONE * amplitude), // Edge 0-64
            (&[0, 69], -Complex::ONE * amplitude), // Edge 0-69
            (&[0, 64, 69], Complex::ONE * amplitude), // Edges 0-64 and 0-69
            (&[1, 2, 3], Complex::ONE * amplitude),
        ];
        for (set_bits, expected) in cases {
            let mut w = BitString::zero(70);
            for &b in set_bits {
                w.set(b);
            }

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn large_tableau() {
        let circuit = Circuit::new(300, [H(1), T(1), H(78), T(78), H(123), T(123)]).unwrap();

        let amplitude = 2_f64.powf(-1.5);
        let cases: [(&[usize], Complex<f64>); 6] = [
            (&[], Complex::from_polar(amplitude, 0.0)),
            (&[1], Complex::from_polar(amplitude, PI / 4.0)),
            (&[1, 78], Complex::from_polar(amplitude, 2.0 * PI / 4.0)),
            (
                &[1, 78, 123],
                Complex::from_polar(amplitude, 3.0 * PI / 4.0),
            ),
            (&[42], Complex::ZERO),
            (&[1, 42], Complex::ZERO),
        ];
        for (set_bits, expected) in cases {
            let mut w = BitString::zero(300);
            for &b in set_bits {
                w.set(b);
            }

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            assert_almost_eq(result, expected, &w);
        }
    }

    /// The parameters of all these dispatches take up more space than what is uploaded in a single submission.
    #[test]
    fn many_dispatches_with_large_tableau() {
        let mut gates = vec![H(0)];
        gates.extend([T(0); 20]);
        let circuit = Circuit::new(300, gates).unwrap();

        for (bit, expected) in [(false, FRAC_1_SQRT_2), (true, -FRAC_1_SQRT_2)] {
            let mut w = BitString::zero(300);
            if bit {
                w.set(0);
            }

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            assert_almost_eq(result, expected.into(), &w);
        }
    }

    #[test]
    fn convergent_branches_with_different_basis_states() {
        let circuit =
            Circuit::new(8, [H(0), T(0), H(1), H(0), Cnot(1, 0), H(1), Z(0), Tdg(1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b0100_0000 | 0b1100_0000 => Complex { re: 0.5, im: 0.0 },
                0b1000_0000 => Complex { re: -0.5, im: 0.0 },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    /// The sign of the coeff. ratio used by the H gate depends on the tracked basis state,
    /// here through the Z element on qubit 1 after the X gate has set that bit.
    #[test]
    fn h_gate_ratio_depends_on_basis_state_z() {
        let circuit = Circuit::new(2, [H(0), H(1), X(1), Cz(0, 1), H(0)]).unwrap();

        for (i, expected) in [
            (0b0000_0000, Complex::from(0.5_f64.sqrt())),
            (0b1000_0000, Complex::ZERO),
            (0b0100_0000, Complex::ZERO),
            (0b1100_0000, Complex::from(0.5_f64.sqrt())),
        ] {
            let bits = BitString::from_u8_ltr(i);
            let w: BitString = bits.iter().take(2).collect();

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            assert_almost_eq(result, expected, &w);
        }
    }

    /// As above, but through a Y element on the flipped bit itself.
    #[test]
    fn h_gate_ratio_depends_on_basis_state_y() {
        let circuit = Circuit::new(1, [H(0), S(0), X(0), H(0)]).unwrap();

        for (i, expected) in [
            (0b0000_0000, Complex { re: 0.5, im: 0.5 }),
            (0b1000_0000, Complex { re: -0.5, im: 0.5 }),
        ] {
            let bits = BitString::from_u8_ltr(i);
            let w: BitString = bits.iter().take(1).collect();

            let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

            assert_almost_eq(result, expected, &w);
        }
    }

    /// The columns of the CPU-side tableau (64-bit blocks with room for an auxiliary row)
    /// have a length in bits that differs from the GPU-side ones (32-bit blocks without it),
    /// by an amount that changes around these sizes.
    #[test]
    fn block_size_boundaries() {
        for n in [31, 32, 33, 63, 64, 65] {
            let last = n - 1;
            let circuit = Circuit::new(
                n,
                [
                    H(0),
                    T(0),
                    H(last),
                    H(0),
                    Cnot(last, 0),
                    H(last),
                    Z(0),
                    Tdg(last),
                ],
            )
            .unwrap();

            for set_bits in [vec![], vec![0], vec![last], vec![0, last]] {
                let mut w = BitString::zero(n.try_into().unwrap());
                for b in set_bits {
                    w.set(b.try_into().unwrap());
                }

                let result = simulate_circuit_gpu(&w, &circuit, &Config::default());

                let expected = qlit::simulate_circuit(&w, &circuit, &Config::default());
                assert_almost_eq(result, expected, &w);
            }
        }
    }

    #[test]
    fn config_does_not_affect_result() {
        let (w, circuit) = many_paths_circuit();
        let expected = qlit::simulate_circuit(&w, &circuit, &Config::default());
        for config in configs() {
            let result = simulate_circuit_gpu(&w, &circuit, &config);
            assert_almost_eq(result, expected, &w);
        }
    }
}

#[cfg(feature = "gpu")]
mod hybrid {
    use qlit::simulate_circuit_hybrid;

    use super::*;

    #[test]
    #[should_panic]
    fn mismatched_qubit_number() {
        let circuit = Circuit::new(8, []).unwrap();
        let w = BitString::zero(9);
        simulate_circuit_hybrid(&w, &circuit, &Config::default());
    }

    #[test]
    fn zero() {
        let circuit = Circuit::new(8, []).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn x_gate() {
        let circuit = Circuit::new(8, [X(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b1000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn y_gate() {
        let circuit = Circuit::new(8, [Y(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b1000_0000 => Complex::I,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn imaginary() {
        let circuit = Circuit::new(8, [H(0), S(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE / 2_f64.sqrt(),
                0b1000_0000 => Complex::I / 2_f64.sqrt(),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn flipped() {
        let circuit = Circuit::new(8, [H(0), S(0), S(0), H(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b1000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn bell_state() {
        let circuit = Circuit::new(8, [H(0), Cnot(0, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b1100_0000 => Complex::ONE / 2_f64.sqrt(),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn larger_clifford_circuit() {
        let circuit = Circuit::new(
            8,
            [
                H(0),
                H(1),
                S(2),
                H(3),
                S(1),
                S(0),
                Cnot(2, 3),
                S(1),
                H(0),
                S(3),
                Cnot(1, 0),
                S(3),
                H(1),
                S(3),
                S(1),
                S(3),
                H(1),
                Cnot(3, 2),
                H(1),
                Cnot(3, 1),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b0100_0000 | 0b1100_0000 | 0b0011_0000 | 0b0111_0000
                | 0b1011_0000 => Complex::I / 8_f64.sqrt(),
                0b1000_0000 | 0b1111_0000 => -Complex::I / 8_f64.sqrt(),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn only_t_gates() {
        let circuit = Circuit::new(8, [T(0); 5]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn only_tdg_gates() {
        let circuit = Circuit::new(8, [Tdg(0); 5]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex::ONE,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn rx_gates() {
        let (theta, phi) = (1.0, 2.5);
        let circuit = Circuit::new(8, [Rx(theta, 0), H(1), Rx(phi, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            // |+> is an eigenstate of Rx, so qubit 1 only picks up a phase
            let amplitude = 0.5_f64.sqrt();
            let expected = match i {
                0b0000_0000 | 0b0100_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).cos(), -phi / 2.0)
                }
                0b1000_0000 | 0b1100_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).sin(), -phi / 2.0 - PI / 2.0)
                }
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn ry_gates() {
        let (theta, phi) = (1.0, 2.5);
        let circuit = Circuit::new(8, [Ry(theta, 0), H(1), Ry(phi, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let amplitude = 0.5_f64.sqrt();
            let (c0, s0) = ((theta / 2.0).cos(), (theta / 2.0).sin());
            let (c1, s1) = ((phi / 2.0).cos(), (phi / 2.0).sin());
            let expected = match i {
                0b0000_0000 => Complex::ONE * amplitude * c0 * (c1 - s1),
                0b0100_0000 => Complex::ONE * amplitude * c0 * (c1 + s1),
                0b1000_0000 => Complex::ONE * amplitude * s0 * (c1 - s1),
                0b1100_0000 => Complex::ONE * amplitude * s0 * (c1 + s1),
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn rz_gates() {
        let (theta, phi) = (1.0, 2.5);
        let circuit = Circuit::new(8, [H(0), Rz(theta, 0), H(0), H(1), Rz(phi, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let amplitude = 0.5_f64.sqrt();
            let expected = match i {
                0b0000_0000 => Complex::from_polar(amplitude * (theta / 2.0).cos(), -phi / 2.0),
                0b0100_0000 => Complex::from_polar(amplitude * (theta / 2.0).cos(), phi / 2.0),
                0b1000_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).sin(), -phi / 2.0 - PI / 2.0)
                }
                0b1100_0000 => {
                    Complex::from_polar(amplitude * (theta / 2.0).sin(), phi / 2.0 - PI / 2.0)
                }
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    /// Rx(π) = -iX, Ry(π) = -iY and Rz(π) = -iZ.
    #[test]
    fn rotations_by_pi() {
        let circuit = Circuit::new(8, [Rx(PI, 0), Ry(PI, 1), H(2), Rz(PI, 2)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b1100_0000 => Complex {
                    re: -0.5_f64.sqrt(),
                    im: 0.0,
                },
                0b1110_0000 => Complex {
                    re: 0.5_f64.sqrt(),
                    im: 0.0,
                },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn mixed_rotations() {
        let (theta, alpha, beta) = (0.8, 0.5, 1.0);
        let circuit = Circuit::new(
            8,
            [
                H(0),
                Cnot(0, 1),
                Rz(theta, 0),
                Rz(theta, 1),
                Ry(alpha, 2),
                Ry(beta, 2),
                Rx(alpha, 3),
                Rx(beta, 3),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            // Rotations about the same axis add up
            let amplitude = 0.5_f64.sqrt();
            let (c, s) = (((alpha + beta) / 2.0).cos(), ((alpha + beta) / 2.0).sin());
            let bell = match i & 0b1100_0000 {
                0b0000_0000 => Complex::from_polar(amplitude, -theta),
                0b1100_0000 => Complex::from_polar(amplitude, theta),
                _ => Complex::ZERO,
            };
            let ry = if i & 0b0010_0000 == 0 { c } else { s };
            let rx = if i & 0b0001_0000 == 0 {
                Complex::ONE * c
            } else {
                -Complex::I * s
            };
            let expected = match i & 0b0000_1111 {
                0b0000 => bell * ry * rx,
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn smaller_circuit_1() {
        let circuit = Circuit::new(8, [T(0), H(1), H(2), Cnot(1, 0), Cnot(2, 1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b1100_0000 | 0b1010_0000 | 0b0110_0000 => {
                    Complex { re: 0.5, im: 0.0 }
                }
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn smaller_circuit_2() {
        let circuit = Circuit::new(8, [H(0), H(1), Cnot(1, 0), T(0)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b0100_0000 => Complex { re: 0.5, im: 0.0 },
                0b1000_0000 | 0b1100_0000 => Complex {
                    re: 0.125_f64.sqrt(),
                    im: 0.125_f64.sqrt(),
                },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn larger_circuit_1() {
        let circuit = Circuit::new(
            8,
            [
                T(0),
                H(1),
                S(1),
                H(3),
                H(0),
                S(0),
                S(1),
                S(2),
                T(1),
                H(0),
                Cnot(1, 0),
                T(0),
                S(3),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b1101_0000 => Complex { re: 0.25, im: 0.25 },
                0b1000_0000 => Complex {
                    re: 0.125_f64.sqrt(),
                    im: 0.0,
                },
                0b0100_0000 => Complex {
                    re: -0.125_f64.sqrt(),
                    im: 0.0,
                },
                0b1100_0000 => Complex {
                    re: 0.25,
                    im: -0.25,
                },
                0b0001_0000 => Complex {
                    re: -0.25,
                    im: 0.25,
                },
                0b1001_0000 => Complex {
                    re: 0.0,
                    im: 0.125_f64.sqrt(),
                },
                0b0101_0000 => Complex {
                    re: 0.0,
                    im: -0.125_f64.sqrt(),
                },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn larger_circuit_2() {
        let circuit = Circuit::new(
            8,
            [
                Tdg(0),
                H(2),
                H(1),
                Y(2),
                Cnot(1, 0),
                T(0),
                Tdg(0),
                Cnot(2, 1),
                Sdg(1),
                S(2),
                X(0),
                S(0),
                Y(0),
                T(1),
                Tdg(2),
            ],
        )
        .unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 => Complex { re: 0.0, im: -0.5 },
                0b1100_0000 => Complex {
                    re: 2_f64.sqrt() / 4.0,
                    im: -2_f64.sqrt() / 4.0,
                },
                0b1010_0000 => Complex {
                    re: -2_f64.sqrt() / 4.0,
                    im: -2_f64.sqrt() / 4.0,
                },
                0b0110_0000 => Complex { re: 0.0, im: 0.5 },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn linear_cluster_state() {
        let circuit = Circuit::new(8, (0..8).map(H).chain((0..7).map(|q| Cz(q, q + 1)))).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let adjacent_pairs = (0..7).filter(|&q| w.get(q) && w.get(q + 1)).count();
            let expected = match adjacent_pairs % 2 {
                0 => Complex::ONE / 16.0,
                _ => -Complex::ONE / 16.0,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    /// Phase shifts from row multiplication between rows across different bit blocks.
    #[test]
    fn multi_block_phase() {
        let circuit = Circuit::new(70, (0..70).map(H).chain([Cz(0, 64), Cz(0, 69)])).unwrap();

        let amplitude = 2_f64.powi(-35);
        let cases: [(&[usize], Complex<f64>); 7] = [
            (&[], Complex::ONE * amplitude),
            (&[0], Complex::ONE * amplitude),
            (&[64], Complex::ONE * amplitude),
            (&[0, 64], -Complex::ONE * amplitude), // Edge 0-64
            (&[0, 69], -Complex::ONE * amplitude), // Edge 0-69
            (&[0, 64, 69], Complex::ONE * amplitude), // Edges 0-64 and 0-69
            (&[1, 2, 3], Complex::ONE * amplitude),
        ];
        for (set_bits, expected) in cases {
            let mut w = BitString::zero(70);
            for &b in set_bits {
                w.set(b);
            }

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn large_tableau() {
        let circuit = Circuit::new(300, [H(1), T(1), H(78), T(78), H(123), T(123)]).unwrap();

        let amplitude = 2_f64.powf(-1.5);
        let cases: [(&[usize], Complex<f64>); 6] = [
            (&[], Complex::from_polar(amplitude, 0.0)),
            (&[1], Complex::from_polar(amplitude, PI / 4.0)),
            (&[1, 78], Complex::from_polar(amplitude, 2.0 * PI / 4.0)),
            (
                &[1, 78, 123],
                Complex::from_polar(amplitude, 3.0 * PI / 4.0),
            ),
            (&[42], Complex::ZERO),
            (&[1, 42], Complex::ZERO),
        ];
        for (set_bits, expected) in cases {
            let mut w = BitString::zero(300);
            for &b in set_bits {
                w.set(b);
            }

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn convergent_branches_with_different_basis_states() {
        let circuit =
            Circuit::new(8, [H(0), T(0), H(1), H(0), Cnot(1, 0), H(1), Z(0), Tdg(1)]).unwrap();

        for i in 0b0000_0000..=0b1111_1111 {
            let w = BitString::from_u8_ltr(i);

            let result = simulate_circuit_hybrid(&w, &circuit, &Config::default());

            let expected = match i {
                0b0000_0000 | 0b0100_0000 | 0b1100_0000 => Complex { re: 0.5, im: 0.0 },
                0b1000_0000 => Complex { re: -0.5, im: 0.0 },
                _ => Complex::ZERO,
            };
            assert_almost_eq(result, expected, &w);
        }
    }

    #[test]
    fn config_does_not_affect_result() {
        let (w, circuit) = many_paths_circuit();
        let expected = qlit::simulate_circuit(&w, &circuit, &Config::default());
        for config in configs() {
            let result = simulate_circuit_hybrid(&w, &circuit, &config);
            assert_almost_eq(result, expected, &w);
        }
    }
}

/// A circuit with enough non-Clifford gates for both the thread count and memory budgets to matter.
fn many_paths_circuit() -> (BitString, Circuit) {
    let n = 10;
    let layer = |i: u32| [H(i), T(i), Cnot(i, (i + 1) % n), H(i)];
    let circuit = Circuit::new(n, (0..n).flat_map(layer)).unwrap();
    (BitString::zero(n.try_into().unwrap()), circuit)
}

fn configs() -> Vec<Config> {
    let mut configs = vec![];
    for max_threads in [
        MaxThreads::Auto,
        MaxThreads::Count(1.try_into().unwrap()),
        MaxThreads::Count(2.try_into().unwrap()),
        MaxThreads::Count(1000.try_into().unwrap()),
    ] {
        for (cpu_memory_budget, gpu_memory_budget) in [
            (0, u64::MAX),
            (u64::MAX, 0),
            (20_000, 20_000),
            (u64::MAX, u64::MAX),
        ] {
            configs.push(Config {
                max_threads,
                cpu_memory_budget,
                gpu_memory_budget,
                ..Config::default()
            });
        }
    }
    // Also serves to show the GPU adapter/driver etc. in the CI logs.
    configs[0].debug_info = true;
    configs
}

/// Relative tolerance of [`DELTA`], with an absolute floor for expected values near zero.
fn assert_almost_eq(result: Complex<f64>, expected: Complex<f64>, w: &BitString) {
    let tolerance = (DELTA * expected.norm()).max(ABS_DELTA);
    let diff = (result - expected).norm();
    assert!(
        diff < tolerance,
        "w={}\nresult={result:?}\nexpected={expected:?}\ndifference={diff}",
        w.iter()
            .map(|b| if b { '1' } else { '0' })
            .collect::<String>(),
    );
}
