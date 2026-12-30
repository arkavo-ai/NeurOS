//! Sealed Generation manifest (`generation.json`) builder/verifier and
//! Raspberry Pi Imager Repository JSON V4 (`os_list.json`) generator.
//!
//! Aligns with `docs/ARCHITECTURE.md` §4–§5 (ML-DSA-44 / SHA-256 PKI and
//! `arkavo-org/activity` transparency-log binding).

use neuros_isa::{canonical_word_isa_hash, sha256_file, sha256_prefixed, trace::utc_now_iso8601};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BootArtifact {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErofsArtifact {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub verity_root_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelArtifact {
    pub role: String,
    pub format: String,
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GenerationArtifacts {
    pub boot_img: BootArtifact,
    pub erofs_img: ErofsArtifact,
    pub models: Vec<ModelArtifact>,
}

/// Canonical manifest body hashed to produce `gen_digest`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GenerationBody {
    pub schema_version: u32,
    pub gen_id: String,
    pub target: String,
    pub created_at: String,
    pub git_commit: String,
    pub kernel_release: String,
    pub isa_hash: String,
    pub artifacts: GenerationArtifacts,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReleaseSignature {
    pub algorithm: String,
    pub key_id: String,
    pub digest_alg: String,
    pub status: String,
    pub sig_b64: Option<String>,
    pub tlog_entry: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GenerationManifest {
    pub schema_version: u32,
    pub gen_id: String,
    pub target: String,
    pub created_at: String,
    pub git_commit: String,
    pub kernel_release: String,
    pub isa_hash: String,
    pub gen_digest: String,
    pub artifacts: GenerationArtifacts,
    pub signature: ReleaseSignature,
}

impl GenerationManifest {
    pub fn canonical_body(&self) -> GenerationBody {
        GenerationBody {
            schema_version: self.schema_version,
            gen_id: self.gen_id.clone(),
            target: self.target.clone(),
            created_at: self.created_at.clone(),
            git_commit: self.git_commit.clone(),
            kernel_release: self.kernel_release.clone(),
            isa_hash: self.isa_hash.clone(),
            artifacts: self.artifacts.clone(),
        }
    }

    pub fn compute_gen_digest(body: &GenerationBody) -> Result<String, String> {
        let canonical =
            serde_json::to_vec(body).map_err(|e| format!("canonical serialize failed: {e}"))?;
        Ok(sha256_prefixed(&canonical))
    }
}

pub struct BuildManifestArgs<'a> {
    pub gen_id: &'a str,
    pub target: &'a str,
    pub git_commit: &'a str,
    pub kernel_release: &'a str,
    pub boot_img: &'a Path,
    pub erofs_img: &'a Path,
    pub verity_root_hash: &'a str,
    pub model_specs: &'a [String], // "role:format:path"
    pub key_id: &'a str,
    pub sig_b64: Option<&'a str>,
    pub output: &'a Path,
}

pub fn build_generation_manifest(
    args: BuildManifestArgs<'_>,
) -> Result<GenerationManifest, String> {
    if args.verity_root_hash.len() != 64
        || !args.verity_root_hash.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(format!(
            "invalid verity_root_hash '{}': expected 64 hex characters",
            args.verity_root_hash
        ));
    }

    let (boot_bytes, boot_sha) = sha256_file(args.boot_img)
        .map_err(|e| format!("failed hashing boot_img {}: {e}", args.boot_img.display()))?;
    let (erofs_bytes, erofs_sha) = sha256_file(args.erofs_img)
        .map_err(|e| format!("failed hashing erofs_img {}: {e}", args.erofs_img.display()))?;

    let mut models = Vec::with_capacity(args.model_specs.len());
    for spec in args.model_specs {
        let parts: Vec<&str> = spec.splitn(3, ':').collect();
        if parts.len() != 3 {
            return Err(format!(
                "invalid --model '{spec}'; expected 'role:format:path'"
            ));
        }
        let mpath = Path::new(parts[2]);
        let (m_bytes, m_sha) = sha256_file(mpath)
            .map_err(|e| format!("failed hashing model {}: {e}", mpath.display()))?;
        let fname = mpath
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid model filename {}", mpath.display()))?
            .to_string();
        models.push(ModelArtifact {
            role: parts[0].to_string(),
            format: parts[1].to_string(),
            file: fname,
            bytes: m_bytes,
            sha256: m_sha,
        });
    }

    let boot_name = args
        .boot_img
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("invalid boot_img filename")?;
    let erofs_name = args
        .erofs_img
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("invalid erofs_img filename")?;

    let body = GenerationBody {
        schema_version: 1,
        gen_id: args.gen_id.to_string(),
        target: args.target.to_string(),
        created_at: utc_now_iso8601(),
        git_commit: args.git_commit.to_string(),
        kernel_release: args.kernel_release.to_string(),
        isa_hash: canonical_word_isa_hash(),
        artifacts: GenerationArtifacts {
            boot_img: BootArtifact {
                path: format!("{}/{boot_name}", args.target),
                bytes: boot_bytes,
                sha256: boot_sha,
            },
            erofs_img: ErofsArtifact {
                path: format!("{}/{erofs_name}", args.target),
                bytes: erofs_bytes,
                sha256: erofs_sha,
                verity_root_hash: args.verity_root_hash.to_ascii_lowercase(),
            },
            models,
        },
    };

    let gen_digest = GenerationManifest::compute_gen_digest(&body)?;
    let sig_status = if args.sig_b64.is_some() {
        "signed"
    } else {
        "unsigned"
    };
    let manifest = GenerationManifest {
        schema_version: body.schema_version,
        gen_id: body.gen_id,
        target: body.target,
        created_at: body.created_at,
        git_commit: body.git_commit,
        kernel_release: body.kernel_release,
        isa_hash: body.isa_hash,
        gen_digest,
        artifacts: body.artifacts,
        signature: ReleaseSignature {
            algorithm: "ml-dsa-44".to_string(),
            key_id: args.key_id.to_string(),
            digest_alg: "sha256".to_string(),
            status: sig_status.to_string(),
            sig_b64: args.sig_b64.map(str::to_string),
            tlog_entry: format!("https://activity.arkavo.org/neuros/{}", args.gen_id),
        },
    };

    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating dir {}: {e}", parent.display()))?;
        }
    }
    let json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("failed serializing generation.json: {e}"))?;
    fs::write(args.output, format!("{json}\n"))
        .map_err(|e| format!("failed writing {}: {e}", args.output.display()))?;
    Ok(manifest)
}

pub fn verify_generation_manifest(
    manifest_path: &Path,
    artifacts_root: Option<&Path>,
    require_signed: bool,
) -> Result<GenerationManifest, String> {
    let raw = fs::read_to_string(manifest_path)
        .map_err(|e| format!("failed reading {}: {e}", manifest_path.display()))?;
    let manifest: GenerationManifest = serde_json::from_str(&raw)
        .map_err(|e| format!("failed parsing {}: {e}", manifest_path.display()))?;

    let expected_digest = GenerationManifest::compute_gen_digest(&manifest.canonical_body())?;
    if manifest.gen_digest != expected_digest {
        return Err(format!(
            "gen_digest mismatch: manifest has '{}', recomputed '{expected_digest}'",
            manifest.gen_digest
        ));
    }

    if require_signed
        && (manifest.signature.status != "signed"
            || manifest
                .signature
                .sig_b64
                .as_deref()
                .is_none_or(str::is_empty))
    {
        return Err("manifest is unsigned (--require-signed enforced fail-closed)".into());
    }

    if let Some(root) = artifacts_root {
        let resolve = |rel: &str| {
            let direct = root.join(rel);
            if direct.exists() {
                direct
            } else {
                let fname = Path::new(rel)
                    .file_name()
                    .map(|f| root.join(f))
                    .unwrap_or(direct);
                fname
            }
        };

        let check_file = |rel: &str, want_bytes: u64, want_sha: &str| -> Result<(), String> {
            let p = resolve(rel);
            let (got_bytes, got_sha) = sha256_file(&p)
                .map_err(|e| format!("missing/unreadable artifact '{}': {e}", p.display()))?;
            if got_bytes != want_bytes {
                return Err(format!(
                    "artifact '{}' size mismatch: expected {want_bytes}B, got {got_bytes}B",
                    p.display()
                ));
            }
            if got_sha != want_sha {
                return Err(format!(
                    "artifact '{}' SHA-256 mismatch: expected {want_sha}, got {got_sha}",
                    p.display()
                ));
            }
            Ok(())
        };

        check_file(
            &manifest.artifacts.boot_img.path,
            manifest.artifacts.boot_img.bytes,
            &manifest.artifacts.boot_img.sha256,
        )?;
        check_file(
            &manifest.artifacts.erofs_img.path,
            manifest.artifacts.erofs_img.bytes,
            &manifest.artifacts.erofs_img.sha256,
        )?;
        for m in &manifest.artifacts.models {
            check_file(&m.file, m.bytes, &m.sha256)?;
        }
    }

    Ok(manifest)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImagerDevice {
    pub name: String,
    pub tags: Vec<String>,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImagerHeader {
    pub latest_version: String,
    pub url: String,
    pub devices: Vec<ImagerDevice>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImagerOsEntry {
    pub name: String,
    pub description: String,
    pub url: String,
    pub icon: String,
    pub release_date: String,
    pub extract_size: u64,
    pub extract_sha256: String,
    pub image_download_size: u64,
    pub image_download_sha256: String,
    pub init_format: String,
    pub devices: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OsListV4 {
    pub imager: ImagerHeader,
    pub os_list: Vec<ImagerOsEntry>,
}

pub struct OsListArgs<'a> {
    pub name: &'a str,
    pub description: &'a str,
    pub download_url: &'a str,
    pub release_date: &'a str,
    pub compressed_img_xz: &'a Path,
    pub uncompressed_img: &'a Path,
    pub output: &'a Path,
}

/// Generate a Raspberry Pi Imager Repository JSON V4 `os_list.json` strictly from real
/// compressed + uncompressed release image files (zero placeholder hashes permitted).
pub fn generate_os_list_v4(args: OsListArgs<'_>) -> Result<OsListV4, String> {
    if !args.download_url.starts_with("https://") {
        return Err("download_url must use https://".into());
    }
    let (dl_size, dl_sha) = sha256_file(args.compressed_img_xz).map_err(|e| {
        format!(
            "failed hashing compressed image {}: {e}",
            args.compressed_img_xz.display()
        )
    })?;
    let (ext_size, ext_sha) = sha256_file(args.uncompressed_img).map_err(|e| {
        format!(
            "failed hashing uncompressed image {}: {e}",
            args.uncompressed_img.display()
        )
    })?;
    if dl_size == 0 || ext_size == 0 {
        return Err("release image files must be non-empty".into());
    }

    let doc = OsListV4 {
        imager: ImagerHeader {
            latest_version: "2.0.6".to_string(),
            url: "https://arkavo-ai.github.io/NeurOS/os_list.json".to_string(),
            devices: vec![ImagerDevice {
                name: "Raspberry Pi 5".to_string(),
                tags: vec!["pi5-64bit".to_string()],
                description: "Raspberry Pi 5 (4 KB page kernel8.img + optional AI HAT+ 2)"
                    .to_string(),
            }],
        },
        os_list: vec![ImagerOsEntry {
            name: args.name.to_string(),
            description: args.description.to_string(),
            url: args.download_url.to_string(),
            icon: "https://raw.githubusercontent.com/arkavo-ai/NeurOS/main/docs/icon.png"
                .to_string(),
            release_date: args.release_date.to_string(),
            extract_size: ext_size,
            extract_sha256: ext_sha,
            image_download_size: dl_size,
            image_download_sha256: dl_sha,
            init_format: "cloudinit-rpi".to_string(),
            devices: vec!["pi5-64bit".to_string()],
        }],
    };

    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating dir {}: {e}", parent.display()))?;
        }
    }
    let json = serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("failed serializing os_list.json: {e}"))?;
    fs::write(args.output, format!("{json}\n"))
        .map_err(|e| format!("failed writing {}: {e}", args.output.display()))?;
    Ok(doc)
}
