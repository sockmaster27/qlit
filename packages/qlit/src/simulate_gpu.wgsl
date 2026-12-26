// Every entry point in this file is a step that can be performed on the states stored in ws and w_coeffs.
// They all have the same inputs: The states themselves, and the parameters of the step.
// See simulate_gpu.rs for how the steps are put together.

const BLOCK_SIZE: u32 = 32;
alias BitBlock = u32;

// The basis state of each state, packed as w_block_size() blocks per state.
@group(0) @binding(0) var<storage, read_write> ws: array<BitBlock>;
// The coefficient of the basis state of each state.
@group(0) @binding(1) var<storage, read_write> w_coeffs: array<Complex>;
@group(0) @binding(2) var<storage, read> params: Params;

// Must match Params::encode in simulate_gpu.rs.
// Each step only uses some of these, and the rest are zero.
struct Params {
    // The number of qubits.
    n: u32,
    // The current number of active c columns in the tableau.
    c_cols: u32,

    // The qubit that the gate acts on.
    qubit: u32,
    // The coefficients of a piz gate.
    ci: Complex,
    cz: Complex,
    // The c of a dedup_apply_piz_gate.
    c: u32,

    // The shared part of the coefficient ratios used by update_before_h.
    ratio: Complex,
    // Bitmask where bit j holds the j'th c bit of the row used by update_before_h.
    c_mask: u32,

    // The number of gates in data.
    gate_count: u32,
    // The number of tableau rows in data.
    row_count: u32,
    // Whatever doesn't have a fixed size. See each step for its contents.
    data: array<u32>,
}


// params.data contains three elements for each gate: Its type, and the (up to) two qubits it acts on.
@compute
@workgroup_size(64)
fn apply_gates(
    @builtin(global_invocation_id) id: vec3<u32>
) {
    // Assign one thread to each contained state.
    // The corresponding updates to the tableau are applied on the CPU.
    let state_index = id.x;
    if state_index >= contained_states() {
        return;
    }

    for (var i: u32 = 0; i < params.gate_count; i += 1) {
        let a = params.data[3 * i + 1];
        let b = params.data[3 * i + 2];
        switch params.data[3 * i] {
            case 0: {
                // CNOT
                if w_bit(state_index, a) {
                    flip_w_bit(state_index, b);
                }
            }
            case 1: {
                // CZ
                if w_bit(state_index, a) && w_bit(state_index, b) {
                    w_coeffs[state_index] = mul_minus_one(w_coeffs[state_index]);
                }
            }
            case 2: {
                // X
                flip_w_bit(state_index, a);
            }
            case 3: {
                // Y
                if w_bit(state_index, a) {
                    w_coeffs[state_index] = mul_minus_i(w_coeffs[state_index]);
                } else {
                    w_coeffs[state_index] = mul_i(w_coeffs[state_index]);
                }
                flip_w_bit(state_index, a);
            }
            case 4: {
                // Z
                if w_bit(state_index, a) {
                    w_coeffs[state_index] = mul_minus_one(w_coeffs[state_index]);
                }
            }
            case 5: {
                // S
                if w_bit(state_index, a) {
                    w_coeffs[state_index] = mul_i(w_coeffs[state_index]);
                }
            }
            case 6: {
                // Sdg
                if w_bit(state_index, a) {
                    w_coeffs[state_index] = mul_minus_i(w_coeffs[state_index]);
                }
            }
            default: {}
        }
    }
}


@compute
@workgroup_size(64)
fn fork_apply_piz_gate(
    @builtin(global_invocation_id) id: vec3<u32>
) {
    // Assign one thread to each contained state.
    // The corresponding fork of the tableau is performed on the CPU.
    if id.x >= contained_states() {
        return;
    }
    let index_i = id.x;
    let index_z = id.x + contained_states();

    for (var b = 0u; b < w_block_size(); b += 1) {
        ws[index_z * w_block_size() + b] = ws[index_i * w_block_size() + b];
    }
    w_coeffs[index_z] = w_coeffs[index_i];

    w_coeffs[index_i] = mul(w_coeffs[index_i], params.ci);

    if w_bit(index_z, params.qubit) {
        w_coeffs[index_z] = mul_minus_one(w_coeffs[index_z]);
    }
    w_coeffs[index_z] = mul(w_coeffs[index_z], params.cz);
}

@compute
@workgroup_size(64)
fn dedup_apply_piz_gate_c_zero(
    @builtin(global_invocation_id) id: vec3<u32>
) {
    let state_index = id.x;
    if state_index >= contained_states() {
        return;
    }

    var z_coeff = w_coeffs[state_index];
    if w_bit(state_index, params.qubit) {
        z_coeff = mul_minus_one(z_coeff);
    }
    w_coeffs[state_index] = add(mul(params.ci, w_coeffs[state_index]), mul(params.cz, z_coeff));
}

// params.data contains the rows of the tableau.
@compute
@workgroup_size(64)
fn dedup_apply_piz_gate(
    @builtin(global_invocation_id) id: vec3<u32>
) {
    let m = id.x;
    if m >= contained_states() / 2 {
        return;
    }

    let i = xor_pair(m, params.c);
    var z_coeff1 = w_coeffs[i.y];
    var z_coeff2 = w_coeffs[i.x];
    if w_bit(i.y, params.qubit) {
        z_coeff1 = mul_minus_one(z_coeff1);
    }
    if w_bit(i.x, params.qubit) {
        z_coeff2 = mul_minus_one(z_coeff2);
    }
    if !w_equal(i.x, i.y) {
        z_coeff1 = mul(z_coeff1, coeff_ratio(i.y, i.x, i.x));
        z_coeff2 = mul(z_coeff2, coeff_ratio(i.x, i.y, i.y));
    }
    
    w_coeffs[i.x] = add(mul(params.ci, w_coeffs[i.x]), mul(params.cz, z_coeff1));
    w_coeffs[i.y] = add(mul(params.ci, w_coeffs[i.y]), mul(params.cz, z_coeff2));
}

// Get the m'th pair of state indices of the form (i, i ^ c), where c must be non-zero.
// As m goes from 0 to contained_states() / 2, every state occurs in exactly one pair,
// so each thread can update both states of its pair without interfering with the others.
fn xor_pair(m: u32, c: u32) -> vec2<u32> {
    let low_mask = (1u << countTrailingZeros(c)) - 1;
    let high_bits = (m & ~low_mask) << 1;
    let low_bits = m & low_mask;
    let i = high_bits | low_bits;
    return vec2(i, i ^ c);
}


// params.data contains the z bits of the single relevant row of the (RREF) tableau, packed in the same way as each w in ws.
@compute
@workgroup_size(64)
fn update_before_h(
    @builtin(global_invocation_id) id: vec3<u32>
) {
    // Assign one thread to each contained state.
    let state_index = id.x;
    if state_index >= contained_states() {
        return;
    }

    let r = coeff_ratio_flipped_bit(state_index);
    if !eq(r, Complex(-1.0, 0.0)) {
        w_coeffs[state_index] = mul(w_coeffs[state_index], div_real(add_real(r, 1.0), sqrt(2.0)));
        unset_w_bit(state_index, params.qubit);
    } else {
        if w_bit(state_index, params.qubit) {
            w_coeffs[state_index] = mul_real(w_coeffs[state_index], -2.0 / sqrt(2.0));
        } else {
            w_coeffs[state_index] = mul_real(w_coeffs[state_index], 2.0 / sqrt(2.0));
        }
        set_w_bit(state_index, params.qubit);
    }
}

// Same as coeff_ratio but with w1 and s both being state_index and w2 being w1 but with the params.qubit'th bit flipped.
// Only needs the single row described by params.
fn coeff_ratio_flipped_bit(state_index: u32) -> Complex {
    // Respect the sign of the state_index'th state.
    var negations = countOneBits(state_index & params.c_mask);
    // Every Z or Y element at a position where w1 is 1 contributes a factor of -1.
    let state_offset = w_block_size() * state_index;
    for (var b: u32 = 0; b < w_block_size(); b += 1) {
        negations += countOneBits(ws[state_offset + b] & params.data[b]);
    }

    if (negations % 2u) != 0u {
        return mul_minus_one(params.ratio);
    }
    return params.ratio;
}


// Turn each coefficient into the corresponding state's contribution to the final result.
// params.data contains the rows of the tableau, followed by the basis state to compute the coefficient of, packed in the same way as each w in ws.
@compute
@workgroup_size(64)
fn compute_output(
    @builtin(global_invocation_id) id: vec3<u32>
) {
    // Assign one thread to each contained state.
    let state_index = id.x;
    if state_index >= contained_states() {
        return;
    }

    let r = coeff_ratio(state_index, W_TARGET, state_index);
    w_coeffs[state_index] = mul(w_coeffs[state_index], r);
}


// Get the coefficient of the basis state w2 divided by that of w1, within the s'th state.
// w1 and w2 are given by their index in ws, or as W_TARGET.
//
// Each row of the tableau describes how to get from any basis state, w, to another one, w ^ x, along with the ratio between them:
//     coeff(w ^ x) = i^phase * (-1)^|w & z| * (-1)^|s & c| * coeff(w)
// We start at w1, and apply one row at a time until we get to w2, multiplying the ratios along the way.
//
// Since the tableau is in RREF, each row is the only one that flips its own pivot.
// So the rows we need to apply are exactly the ones where w1 and w2 differ at the pivot.
fn coeff_ratio(w1: u32, w2: u32, s: u32) -> Complex {
    // We encode the result as i^phase, and let the phase wrap around modulo 4.
    var phase: u32 = 0;

    // Each block of w can be handled independently.
    for (var b: u32 = 0; b < w_block_size(); b += 1) {
        var w = w_block(w1, b);
        for (var row: u32 = 0; row < params.row_count; row += 1) {
            if !differs_at_pivot(w1, w2, row) {
                continue;
            }
            if b == 0 {
                // This part is shared by all the blocks, so only count it once.
                phase += row_phase(row) + 2 * countOneBits(s & row_c(row));
            }
            phase += 2 * countOneBits(w & row_z(row, b));
            w ^= row_x(row, b);
        }
        if w != w_block(w2, b) {
            // There is no way to get from w1 to w2.
            return Complex(0.0, 0.0);
        }
    }
    return i_pow(phase);
}
fn differs_at_pivot(w1: u32, w2: u32, row: u32) -> bool {
    let pivot = row_pivot(row);
    let b = pivot / BLOCK_SIZE;
    return ((w_block(w1, b) ^ w_block(w2, b)) & bitmask(pivot % BLOCK_SIZE)) != 0;
}


// The following functions read the rows of the tableau from params.data, for the steps that have them.
// The tableau is in RREF, and the rows without a pivot are left out.
//
// Each row is laid out as: pivot, phase, c, x (w_block_size() blocks), z (w_block_size() blocks)
// See ExtendedTableau::serialize_rref in tableau.rs.

fn row_size() -> u32 {
    return 3 + 2 * w_block_size();
}
// Get the first qubit with a set x bit.
fn row_pivot(row: u32) -> u32 {
    return params.data[row * row_size()];
}
// Get the phase, where i^phase is the part of the ratio that is the same for all states and basis states.
fn row_phase(row: u32) -> u32 {
    return params.data[row * row_size() + 1];
}
// Get the bitmask where bit j is the j'th c bit.
fn row_c(row: u32) -> u32 {
    return params.data[row * row_size() + 2];
}
// Get the b'th block of the x bits, packed in the same way as each w in ws.
fn row_x(row: u32, b: u32) -> BitBlock {
    return params.data[row * row_size() + 3 + b];
}
// Get the b'th block of the z bits, packed in the same way as each w in ws.
fn row_z(row: u32, b: u32) -> BitBlock {
    return params.data[row * row_size() + 3 + w_block_size() + b];
}

// Get the number of states currently represented by the tableau.
fn contained_states() -> u32 {
    return 1u << params.c_cols;
}

fn w_block_size() -> u32 {
    return div_ceil(params.n, BLOCK_SIZE);
}

// Used in place of a state index to refer to the basis state following the tableau rows in params.data.
const W_TARGET: u32 = 0xffffffff;
// Get the b'th block of the given basis state.
fn w_block(state_index: u32, b: u32) -> BitBlock {
    if state_index == W_TARGET {
        return params.data[params.row_count * row_size() + b];
    }
    return ws[w_block_size() * state_index + b];
}
fn w_bit(state_index: u32, q: u32) -> bool {
    let state_offset = w_block_size() * state_index;
    let block_index = state_offset + (q / BLOCK_SIZE);
    let bit_index = q % BLOCK_SIZE;
    return (ws[block_index] & bitmask(bit_index)) != 0;
}
fn w_equal(a: u32, b: u32) -> bool {
    for (var k: u32 = 0; k < w_block_size(); k += 1) {
        if ws[a * w_block_size() + k] != ws[b * w_block_size() + k] {
            return false;
        }
    }
    return true;
}
fn flip_w_bit(state_index: u32, q: u32) {
    let state_offset = w_block_size() * state_index;
    let block_index = state_offset + (q / BLOCK_SIZE);
    let bit_index = q % BLOCK_SIZE;
    ws[block_index] ^= bitmask(bit_index);
}
fn set_w_bit(state_index: u32, q: u32) {
    let state_offset = w_block_size() * state_index;
    let block_index = state_offset + (q / BLOCK_SIZE);
    let bit_index = q % BLOCK_SIZE;
    ws[block_index] |= bitmask(bit_index);
}
fn unset_w_bit(state_index: u32, q: u32) {
    let state_offset = w_block_size() * state_index;
    let block_index = state_offset + (q / BLOCK_SIZE);
    let bit_index = q % BLOCK_SIZE;
    ws[block_index] &= ~bitmask(bit_index);
}

// Get the bitmask for the i'th bit, e.g.
// bitmask(0) -> 10000000
// bitmask(1) -> 01000000
// bitmask(6) -> 00000010
fn bitmask(i: u32) -> BitBlock {
    return 1u << (BLOCK_SIZE - 1u - i);
}
// Divide a by b and round up.
fn div_ceil(a: u32, b: u32) -> u32 {
    return (a + b - 1) / b;
}


struct Complex {
    re: f32,
    im: f32,
}
fn eq(c1: Complex, c2: Complex) -> bool {
    return c1.re == c2.re && c1.im == c2.im;
}
fn add(c1: Complex, c2: Complex) -> Complex {
    return Complex(c1.re + c2.re, c1.im + c2.im);
}
fn add_real(c1: Complex, f2: f32) -> Complex {
    return Complex(c1.re + f2, c1.im);
}
fn div_real(c1: Complex, f2: f32) -> Complex {
    return Complex(c1.re / f2, c1.im / f2);
}
fn mul(c1: Complex, c2: Complex) -> Complex {
    return Complex(
        c1.re * c2.re - c1.im * c2.im,
        c1.re * c2.im + c1.im * c2.re,
    );
}
fn mul_real(c1: Complex, f2: f32) -> Complex {
    return Complex(
        c1.re * f2,
        c1.im * f2,
    );
}
fn mul_minus_one(c: Complex) -> Complex {
    return Complex(-c.re, -c.im);
}
fn mul_i(c: Complex) -> Complex {
    return Complex(-c.im, c.re);
}
fn mul_minus_i(c: Complex) -> Complex {
    return Complex(c.im, -c.re);
}
// Get i^phase.
fn i_pow(phase: u32) -> Complex {
    switch phase % 4 {
        case 0: {
            return Complex(1.0, 0.0);
        }
        case 1: {
            return Complex(0.0, 1.0);
        }
        case 2: {
            return Complex(-1.0, 0.0);
        }
        default: {
            return Complex(0.0, -1.0);
        }
    }
}
