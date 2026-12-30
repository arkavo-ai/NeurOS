//! NeurOS op-token ISA (`nisa-v0.1`), `torg-mask`-style deterministic FSM logit masking,
//! fail-closed eBPF-style static verifier, 1:1 shadow-trace decompiler, and virtual
//! Raspberry Pi 5 + AI HAT+ 2 hardware runtime.

pub mod isa;
pub mod manifest;
pub mod mask;
pub mod trace;
pub mod verifier;

pub use isa::{
    encode_op_tokens, parse_program_asm, Instruction, OpCode, ParseError, Program, ISA_HASH,
    SCHEMA_VERSION,
};
pub use manifest::{
    CapabilityKind, CapabilitySpec, Fixture, FixtureExpectation, FixtureSuite,
    HardwarePackManifest, InitialHardwareState,
};
pub use mask::{
    ConstrainedDecoder, DecodeError, FsmToken, LogitMask, ProgramBuilder, TokenMapping,
};
pub use trace::{
    run_fixture_to_trace, run_fixture_to_trace_at, PiiError, PiiScrubber, TraceRecord,
};
pub use verifier::{ExecutionOutcome, StaticVerifier, Verdict, VerifyRejection, VirtualPiRuntime};
