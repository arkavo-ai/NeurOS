//! NeurOS op-token ISA (`nisa-v0.1`), 32-bit packed word codec, `torg-mask`-style deterministic
//! FSM logit masking, fail-closed path-sensitive static verifier, composite RLVR reward engine,
//! 1:1 shadow-trace decompiler, and virtual Raspberry Pi 5 + AI HAT+ 2 hardware runtime.

pub mod isa;
pub mod manifest;
pub mod mask;
pub mod reward;
pub mod sha256;
pub mod trace;
pub mod verifier;
pub mod word;

pub use isa::{
    encode_op_tokens, parse_program_asm, Instruction, OpCode, ParseError, Program, ISA_HASH,
    SCHEMA_VERSION,
};
pub use manifest::{
    AdversarialCase, AdversarialSuite, CapabilityKind, CapabilitySpec, FaultCase, Fixture,
    FixtureExpectation, FixtureSuite, HardwarePackManifest, InitialHardwareState,
};
pub use mask::{
    ConstrainedDecoder, DecodeError, FsmToken, LogitMask, ProgramBuilder, TokenMapping,
};
pub use reward::{score_program, RewardBreakdown, RewardConfig};
pub use sha256::{sha256_bytes, sha256_file, sha256_hex, sha256_prefixed, Sha256};
pub use trace::{
    run_fixture_to_trace, run_fixture_to_trace_at, PiiError, PiiScrubber, TraceRecord,
};
pub use verifier::{ExecutionOutcome, StaticVerifier, Verdict, VerifyRejection, VirtualPiRuntime};
pub use word::{
    canonical_word_isa_hash, canonical_word_opcode_table_json, lower_program_to_words,
    PackedVerifier, PackedVerifyError, PackedVerifyResult, PackedWord, WordOpCode,
};
