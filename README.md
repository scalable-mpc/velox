# Velox: Scalable, Fast, and Post-Quantum Asynchronous MPC from Hash functions

<img src="images/velox_logo.png" width="400"/>

This repository implements Velox, an asynchronous MPC protocol that only uses lightweight cryptography (AES symmetric-key encryption and SHA256 Hash functions), accepted for publication in ACM CCS 2025. The paper is available [here](https://eprint.iacr.org/2025/1630). 
If you utilize this repository, please consider citing our work. 
```
@misc{bandarupalli2025velox,
      author = {Akhil Bandarupalli and Xiaoyu Ji and Aniket Kate and Chen-Da Liu-Zhang and Daniel Pollmann and Yifan Song},
      title = {Velox: Scalable Fair Asynchronous MPC from Lightweight Cryptography},
      howpublished = {ACM CCS 2025},
      year = {2025},
      note = {\url{https://eprint.iacr.org/2025/1630}},
      url = {https://eprint.iacr.org/2025/1630}
}
```

This code has been written as a research prototype and has not been vetted for security. Therefore, this repository can contain serious security vulnerabilities. Please use at your own risk. 

# Quick Start
We describe the steps to run this artifact. 

## Hardware and OS setup
1. This artifact has been run and tested on `x86_64` and `x64` architectures. However, we are unaware of any issues that would prevent this artifact from running on `x86` architectures. 

2. This artifact has been run and tested on Ubuntu OS (versions 20,22,24) following the Debian distro. However, we are unaware of any issues that would prevent this artifact from running on Fedora distros like CentOS and Red Hat Linux. 

## Rust installation and Cargo setup
The repository uses the `Cargo` build tool. The compatibility between dependencies has been tested for Rust version `1.97.1`, the version pinned in `rust-toolchain.toml`.

3. **Install Rust and Cargo**: Run the set of following commands to install the toolchain required to compile code written in Rust and create binary executable files. 
```bash
sudo apt-get update
sudo apt-get -y upgrade
sudo apt-get -y autoremove
sudo apt-get -y install build-essential
sudo apt-get -y install cmake
sudo apt-get -y install curl
# Install rust (non-interactive)
curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source $HOME/.cargo/env
rustup install 1.97.1
```
4. Build the repository using the following command. The command should be run in the directory containing the `Cargo.toml` file. 
```bash
cargo build --release
mkdir -p logs
```
If the build fails because of lack of `lgmp` files, install the `libgmp3-dev` dependency using the following command and try again.
```
sudo apt-get install libgmp3-dev
```

5. **Generate Configuration Files**: Configuration files are not checked in; generate them for each number of parties `n` you want to run. The scripts look for them in `testdata/<n>/`, so name the directory after `n`. The command also writes `ip_file`, the parties' addresses, at the repository root.
```bash
mkdir -p testdata/4
./target/release/config --base_port 15000 --client_base_port 19000 --client_run_port 19500 --NumNodes 4 --blocksize 100 --delay 100 --target testdata/4/ --local true
```

## Running the code
6. **Generate Inputs**: Generate files containing the inputs of each party. These files need to be placed in `testdata/inputs/` directory. A sample code in `python` has been provided to automatically generate these inputs. Run the following from the repository root. 
```bash
cd testdata/inputs/ && python3 inp_gen.py && cd ../..
```
This command generates input text files of the form `input_{$i}.txt` in the `testdata/inputs/` folder. 

7. **Run the protocol**: After generating the configuration files, run the script `test.sh` in the scripts folder from the repository root.
The protocol takes the following command line arguments.
- num_parties: The number of parties $n$ participating in the protocol. Its configuration must be in `testdata/{num_parties}/`.
- num_messages: The anonymity set size `k`, which corresponds to the number of inputs to mix.  
- compression_factor: The degree of the polynomial in the multiplication tuple verification phase. A higher degree implies lower round complexity but higher computation complexity. It must be at least 2.
- rand_batches (optional): The number of sub-batches each group of random sharings is dealt in. More sub-batches lower peak memory at large `k`.
```bash
./scripts/test.sh {num_parties} {num_messages} {compression_factor} [rand_batches]
```
Substitute `{num_parties}` with the number of parties and `{num_messages}` with the `k` value, where `k` is the number of messages.  
Example values include `k=256,512,1024...`. 
An example run can be the following. 
```bash
./scripts/test.sh 4 256 10
```
This script starts `n=4` parties. 
Each party $i$ reads the first `k/n` inputs from its input file `testdata/inputs/input_{$i}.txt`. 
Then, parties start the mixing protocol with `k` inputs. 

**Note: Each line in the input file must be at most 28 bytes. This is because the protocol encodes each input into one element of the default field (`m61`, four Mersenne-61 limbs of 7 bytes each). `inp_gen.py` respects this limit.**

8. **Check results in logs**: The termination latencies of each protocol phase are logged into the syncer's log file, `logs/syncer_n_{num_parties}_{num_messages}_{compression_factor}.log`. 
A run with `k=256` finishes within seconds.  
The output of individual parties can be found in individual log files `logs/party-{i}-n_{num_parties}_{num_messages}_{compression_factor}.log`. 
The syncer's log file will contain phase-wise latencies of the protocol. 
As mentioned in the paper, the protocol contains four phases: (a) Preprocessing, (b) Online, (c) Verification, and (d) Output. 
The `syncer` module records the latency (in milliseconds) of each phase and will print it out to the log file in the following format. 
```
INFO [velox::syncer] All n nodes completed the protocol for ID: 1 with latency [862, 862, 863], status {"output"}, and value {[...]}
```
The array of latencies indicate the time at which each party terminated the protocol. 
In the output phase, the syncer's log file will also contain the output of the protocol - a set of shuffled messages input to the protocol. 

9. **Kill processes**: Before running the protocol with another configuration, kill all processes running on the requested ports. 
```bash
sudo lsof -ti:15000-19500 | xargs kill -9
```

# Comparison with other works
Velox is an asynchronous MPC protocol with Fairness that can tolerate $t<\frac{n}{3}$ faulty parties. 
The protocol will terminate when no party behaves maliciously. 
On the other hand, the adversary may abort the protocol - i.e. it can prevent honest parties from getting the output, but will not learn anything about the output of the computation. 
Velox makes progress at network speed and can be deployed in unreliable and unpredictable networks like the internet. 
In contrast, protocols like MP-SPDZ and Turbopack require the network to be synchronous, with a time bound on message delivery, for retaining safety. 

Velox also does not rely on a trusted setup to run preprocessing. 
The protocol starts with a preprocessing phase where it prepares the necessary sharings. 
In contrast, prior asynchronous MPC protocols like HoneyBadgerMPC either have a non-robust synchronous preprocessing phase or rely on a trusted dealer to produce Beaver triples. 
A recent work DumboMPC (USENIX Security'25) improved HoneyBadgerMPC's preprocessing phase.
But their protocol's non-robust preprocessing phase requires $36\times$ the latency of Velox, just to prepare Beaver triples. 
Therefore, Velox is most suited for real-time performance at network speed, in wide-area networks like the internet. 

# Repository Structure

This repository implements the Velox asynchronous MPC engine and the applications built on it. Here's a high-level overview of the directory structure:

```
velox/
├── fields/                   # Finite-field arithmetic (M31, M61 and extensions, prime fields), polynomials, GEMM (AVX SIMD/CUDA)
├── secret_sharing/           # Secret-sharing building blocks
│   ├── acss_ab/              # Asynchronous Complete Secret Sharing with Abort
│   ├── avid_ab/              # Asynchronous Verifiable Information Dispersal with Abort
│   └── sh2t/                 # Degree-2t sharing with Abort
│
├── mpc/                      # The MPC engine: runs the protocol phases for a hosted Application
│   ├── protocol/
│   │   ├── rand_sharings/          # Preprocessing: random sharings, masks, random bits, per-depth reservation
│   │   ├── multiplication/         # Linear, quadratic, weak and masked multiplication; output reconstruction
│   │   ├── online_phase/           # Input dealing, depth scheduling, application reveals
│   │   ├── public_reconstruction/  # Batched public opening shared by multiplication and reveal
│   │   └── tuple_verification/     # Tuple compression, common coin, reveal check
│   └── context.rs            # Per-party engine state and constants
│
├── planner/                  # The Planner: comparison, min/max, truncation, fixed-point ops over the engine
│   ├── api/                  # engine.rs (the engine's Application trait), application.rs (PlannerApplication, Op)
│   ├── ops/                  # One file per op (see "Operations of the Planner"), and the shared steps: drelu.rs (comparison),
│   │                         # fixed_point.rs (truncation), uniform_mask.rs (masks for non-Mersenne primes)
│   ├── primitives/           # edaBits, the carry-tree bitwise less-than, Mersenne-prime arithmetic
│   ├── plan.rs               # Compiles op-depths into engine rounds
│   ├── planner.rs            # The Application the engine hosts, driving the PlannerApplication
│   ├── tests/plaintext.rs    # The Planner against a plaintext engine
│   └── README.md             # The Planner's API
│
├── apps/                     # Applications, each a PlannerApplication with its own binary (lib.rs + main.rs)
│   ├── anonymous_broadcast/  # Anonymous broadcast: a butterfly mixing network shuffles k secret messages (the paper's application)
│   └── reveal_probe/         # End-to-end check of DotProduct and Reveal on the real engine, over any field
│
├── velox/                    # The engine as one dependency for applications: re-exports, CLI arguments, node launch, syncer
├── config/                   # The config binary, which generates per-node configuration files
├── benchmark/                # AWS benchmarking infrastructure and analysis tools
├── testdata/                 # Node configurations (testdata/<n>), party inputs
├── scripts/                  # test.sh
├── docs/                     # Comparison design and other design notes
├── logs/                     # Runtime logs from protocol execution
└── images/                   # Project assets (logo, etc.)
```

## Operations of the Planner

An application gives the Planner one vector operation for each op-depth
(`planner::Op`). Each operation is a fixed list of engine batches. The rounds
below are engine rounds. "Field" is what the field must have: any protocol
field; a field with uniform masks (a Mersenne prime, or a prime
`p = 2^a − 2^b + 1`); or a Mersenne prime field (`m61base`, `m31base`,
`m127base`). The files are in `planner/src/ops/`.

| operation | computes | rounds | field |
|---|---|---|---|
| `Add { x, y }` | `x + y`, elementwise | 0 | any |
| `Mul { x, y }` | `x · y`, elementwise | 1 | any |
| `DotProduct { x, y }` | `Σ_j x[k][j] · y[k][j]`, one inner product for each pair `k` of vectors; the cost of one gate for each pair | 1 | any |
| `Reveal { x }` | opens `x` to every party | 1 | any |
| `MaskReveal { x }` | opens `x + r` for a random `r`, and gives the edaBit of `r` | 1 | uniform masks |
| `Compare { a, b }`, `ComparePub { a, c }` | `[a < b]` (a sharing of 0 or 1), `b` shared or `c` public | 2 + carry-tree levels (8 at `p_bits = 61`) | Mersenne |
| `CompareShort { a, b, k }` | `[a < b]` for `0 ≤ a, b < 2^k`, `k ≤ p_bits − 42` | `1 + ⌈log₂ k⌉` (5 at `k = 16`) | Mersenne |
| `Max { a, b }`, `MaxPub { a, c }` | `max(a, b)`; `ReLU(x)` is `MaxPub(x, 0)` | 3 + tree levels (9 at `p_bits = 61`) | Mersenne |
| `Min { a, b }`, `MinPub { a, c }` | `min(a, b)` | 3 + tree levels (9 at `p_bits = 61`) | Mersenne |
| `Truncate { x, d }` | `Trunc_d(x)`: drops the low `d` bits and keeps the sign; error `{0, ±1, ±2}` (Liu et al.) | 1 | Mersenne |
| `FixedMul { x, y, d }` | `Trunc_d(x · y)`: fixed-point multiplication with `d` fractional bits, in one round; error `{0, ±1, ±2}` | 1 | Mersenne |
| `Mod2m { x, m }` | `x mod 2^m`, exactly, for a bounded unsigned `x` (Catrina–de Hoogh) | 1 + ⌈log₂ m⌉ | Mersenne |
| `LessThanPub { x, c }` | `[x < c]` for `x` and a public `c` in `[0, p)`, exactly (Rabbit) | 1 + ⌈log₂ mask bits⌉ | uniform masks |
| `CanonicalMod2m { x, m }` | `x mod 2^m` for any `x` in `[0, p)`, exactly | 2 + ⌈log₂ mask bits⌉ | uniform masks |
| `CanonicalMod { x, d }` | `x mod d` for any `x` in `[0, p)` and a public `d` that divides `p − 1`, exactly | 2 + ⌈log₂ mask bits⌉ + ⌈log₂ (d − 1)⌉ | uniform masks |

`Compare`, `Max`, `Min`, `Truncate` and `FixedMul` need `|a|, |b|, |x| < 2^{p_bits−2}`
(for `FixedMul`, `|x · y|`). The design and the costs are in
[`docs/comparison.md`](docs/comparison.md); the API is in
[`planner/README.md`](planner/README.md).

## Applications

Each application is a `PlannerApplication`: it gives the Planner one operation
for each op-depth, and the Planner runs it on the engine.

### Applications in this repository

Each has its own binary under `apps/` and runs through `scripts/test.sh`
(`APP_BIN=<name>`).

| application | what it computes | Planner operations | fields |
|---|---|---|---|
| `anonymous_broadcast` | anonymous broadcast: each party gives secret messages, a butterfly mixing network shuffles all `k` messages, and every party learns the messages but not who sent them | `Mul` | any (`m61` default) |
| `reveal_probe` | an end-to-end check of the engine: computes inner products, reveals masked values and checks them | `DotProduct`, `Reveal` | any |

### Applications in other repositories

These applications use velox as a git dependency, pinned to one commit. Each
repository has its own run scripts, benchmark and local results.

| application | what it computes | Planner operations | repository |
|---|---|---|---|
| private ERC20 payments | an ERC20 token with secret balances and amounts and public senders and receivers; each transfer is checked for funds and sign with secure comparisons, and a rejected transfer moves nothing (was `apps/erc20`) | `Compare`, `Mul` | [scalable-mpc/private-erc20-payments](https://github.com/scalable-mpc/private-erc20-payments) |
| threshold FHE decryption | decryption of LWE ciphertexts with a secret-shared key; the noise is removed inside the MPC, over Mersenne-127, by `Mod2m` or by the lookup tables of Zyskind et al. (CCS 2025) (was `apps/fhe_decrypt`) | `Mod2m`, `Mul`, `Reveal` | [scalable-mpc/fhe-decryption](https://github.com/scalable-mpc/fhe-decryption) |
| threshold ML-DSA-44 | post-quantum threshold signatures (Quorus): the parties make a key and FIPS 204 signatures, and check each signature with RustCrypto `ml-dsa` (was `apps/threshold_mldsa`) | `CanonicalMod`, `LessThanPub`, `Mul`, `Reveal` | [scalable-mpc/threshold-mldsa](https://github.com/scalable-mpc/threshold-mldsa) |
| BTX setup | the key setup of batched threshold encryption (BTX, eprint 2026/754; BTE, eprint 2026/760) without a trusted dealer: shares of `τ¹ … τ^{2B}` and their commitments; with `--delta`, Policharla's indexed variant (was `apps/btx_setup`) | `Mul`, `Reveal` | [scalable-mpc/velox-btx-setup](https://github.com/scalable-mpc/velox-btx-setup) |
| Bristol circuits | any `.arith` circuit, with comparison, ReLU, max/min, truncation and fixed-point gates; also the `.arith` format crate and the benchmark of the Planner's operations (was `apps/bristol_circuit`, `circuit/` and `scripts/bench_ops.py`) | `Compare`, `ComparePub`, `Max`, `MaxPub`, `Min`, `Mul`, `Truncate`, `FixedMul` | [scalable-mpc/bristol-circuits](https://github.com/scalable-mpc/bristol-circuits) |

### Running each application

Every application runs through `scripts/test.sh {num_parties} {label} {comp} [rand_batches]`.
Run them from the repository root, after building (step 4). Environment variables pick the application.
`comp` must be at least 2; use 10.

The commands below use `n=10` parties. Generate that configuration first, as in
step 5; the scripts read it from `testdata/10/`:

```bash
mkdir -p testdata/10
./target/release/config --base_port 15000 --client_base_port 19000 --client_run_port 19500 --NumNodes 10 --blocksize 100 --delay 100 --target testdata/10/ --local true
```

Generate anonymous broadcast's inputs as in step 6.

Then run any application:

```bash
# anonymous_broadcast (default; field m61). The 2nd argument is --messages, the anonymity set size k.
./scripts/test.sh 10 256 10

# reveal_probe (any field)
APP_BIN=reveal_probe APP_ARG="--values 4" ./scripts/test.sh 10 probe 10
```

Each party reads its inputs from `testdata/inputs/`: `input_<id>.txt` for
anonymous broadcast. Anonymous broadcast falls back to random inputs when a
file is missing. `TESTDIR` (config directory), `TYPE` (build profile, default
`release`) and `FIELD` override the defaults.

Each run finishes within seconds. The syncer writes phase latencies to
`logs/syncer_n_<n>_<label>_<comp>.log`; a run is done when that log reports `status {"output"}`. Each
party writes its own log to `logs/party-<i>-...log`, where the results are:

| application | what to look for in a party's log |
|---|---|
| `anonymous_broadcast` | `Broadcast output:` the shuffled messages (also in the syncer's log) |
| `reveal_probe` | `reveal_probe: <k> reveals verified` |

`test.sh` kills the previous run's processes. If ports are still held, free them
as in step 9.

Secure comparison, truncation and fixed-point multiplication (issue #5) are
described in [`docs/comparison.md`](docs/comparison.md); the Planner's API in
[`planner/README.md`](planner/README.md). Circuits with those operations as
gates, and their benchmark, are in [scalable-mpc/bristol-circuits](https://github.com/scalable-mpc/bristol-circuits).

# Running in AWS
Please refer to the `benchmark/` directory for instructions to run benchmarks on AWS.

## Performance Results
The following results were achieved in a single-region AWS testbed with `n=16` parties, each party running on a `c5.4xlarge` device with 16 cores and 32 GB RAM.

| k (Anonymity Set Size) | Time (seconds) |
|------------------------|----------------|
| 256                    | 1.32           |
| 512                    | 2.40           |
| 1024                   | 5.62           |


# Dependencies in the codebase
The artifact is organized into the following modules of code.

1. The config directory contains code pertaining to configuring each node in the distributed system. 
Each node requires information about port to use, network addresses of other nodes, symmetric keys to establish pairwise authenticated channels between nodes, and protocol specific configuration parameters. 
Code related to managing and parsing these parameters is in the config directory. 
This library has been borrowed from the libchatter (https://github.com/libdist-rs/libchatter-rs) repository.

2. Networking: This repository uses the libnet-rs (https://github.com/libdist-rs/libnet-rs) networking library. 
Similar libraries include networking library from the narwhal (https://github.com/MystenLabs/sui/tree/main/narwhal/) repository. The nodes use the tcp protocol to send messages to each other.

3. The protocol directory contains code that implements the building blocks of the codebase. 
The protocol employs ACSS, AVID, and Sh2t protocols, which build on smaller building blocks like Reliable Broadcast, Reliable Agreement, and Asynchronous consensus. 
These building blocks have been implemented in the Secure Distributed Computing repository (https://github.com/scalable-mpc/secure-distributed-computing-protocols). 

# Architecture
The following architecture diagram describes the components of Velox and their dependencies. 
The diagram can be interpreted as a Directed Graph with source vertices.
Each source vertex has been implemented using the composing building blocks from the Secure Distributed Computing Repository (https://github.com/scalable-mpc/secure-distributed-computing-protocols).

<img src="images/MPC_component_flow_updated.png"/>

The components Reliable Broadcast, Asynchronous Verifiable Information Dispersal, and Asynchronous Common Subset have been implemented in Secure Distributed Computing Protocols repository (https://github.com/scalable-mpc/secure-distributed-computing-protocols).
The remaining components have been implemented in this repository. 
