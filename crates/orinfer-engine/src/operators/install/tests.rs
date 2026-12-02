use super::*;
use crate::artifact::sha256;
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::Write,
    path::PathBuf,
};

fn fixture(root: &Path) -> PathBuf {
    let package = root.join("source");
    fs::create_dir(&package).unwrap();
    let bundle = safetensors::serialize(
        [("source", b"source"), ("kernel", b"kernel")].map(|(name, data)| {
            (
                name,
                safetensors::tensor::TensorView::new(
                    safetensors::Dtype::U8,
                    vec![data.len()],
                    data,
                )
                .unwrap(),
            )
        }),
        None,
    )
    .unwrap();
    fs::write(package.join("assets.safetensors"), bundle).unwrap();
    let bindings = serde_json::to_vec(&json!({
        "roles":[], "parameters":[[]],
        "choices":[[{"suffix":"","definition":0,"grid":[1,1,1],"arguments":[],
                     "dynamic":null,"plan_contract":true}]],
        "templates":[{"prefix":"kernel","suffix":"","choice":0,
                      "layers":[{"layer":null,"parameters":0}]}]
    }))
    .unwrap();
    fs::write(package.join("bindings.json"), &bindings).unwrap();
    let manifest = json!({
        "schema_version":2, "target":"sm_87",
        "architecture":"qwen3_5", "compute_policy":"int8_quality",
        "config_signature":{}, "prefill_profiles":[], "buffer_contracts":[], "toolchain":{},
        "bindings":{"file":"bindings.json", "sha256":sha256(&bindings)},
        "catalog":{"dynamic":[],
            "assets":[
                {"file":"assets.safetensors", "tensor":"kernel", "sha256":sha256(b"kernel")},
                {"file":"assets.safetensors", "tensor":"source", "sha256":sha256(b"source")}
            ],
            "definitions":[{"module":0, "source":1, "host_abi":1,
                "symbol":"kernel", "block":[32,1,1], "shared_memory_bytes":0,
                "cooperative":false, "parameters":[]}]
        }
    });
    fs::write(
        package.join("package.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    reseal(&package)
}

fn reseal(package: &Path) -> PathBuf {
    let destination = package
        .parent()
        .unwrap()
        .join(sha256(&fs::read(package.join("package.json")).unwrap()));
    if destination != package {
        fs::rename(package, &destination).unwrap();
    }
    destination
}

fn edit_manifest(package: &Path, edit: impl FnOnce(&mut Value)) -> PathBuf {
    let path = package.join("package.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    edit(&mut manifest);
    fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    reseal(package)
}

fn compress(raw: &[u8], path: &Path, xz: bool) {
    let output = File::create(path).unwrap();
    if xz {
        let mut writer =
            lzma_rust2::XzWriter::new(output, lzma_rust2::XzOptions::with_preset(1)).unwrap();
        writer.write_all(raw).unwrap();
        writer.finish().unwrap();
    } else {
        let mut writer = flate2::write::GzEncoder::new(output, flate2::Compression::fast());
        writer.write_all(raw).unwrap();
        writer.finish().unwrap();
    }
}

fn archive(package: &Path, path: &Path, xz: bool) {
    let mut tar = tar::Builder::new(Vec::new());
    tar.append_dir_all(package.file_name().unwrap(), package)
        .unwrap();
    compress(&tar.into_inner().unwrap(), path, xz);
}

fn assert_empty(cache: &Path) {
    assert_eq!(fs::read_dir(cache).unwrap().count(), 0);
}

#[test]
#[cfg(feature = "ascend")]
fn native_a2_installation_checks_plan_identity_before_publishing() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path();
    let source = root.join("native");
    fs::create_dir(&source).unwrap();
    let identity = json!({"file":"unused", "sha256":"0".repeat(64)});
    let plan = serde_json::to_vec(&json!({
        "schema_version":1, "config":identity, "index":identity, "engram":identity,
        "capacity":128, "layers":1, "ranks":[], "rope":{}
    }))
    .unwrap();
    fs::write(source.join("model.json"), &plan).unwrap();
    for (index, digest) in ["0".repeat(64), sha256(&plan)].into_iter().enumerate() {
        fs::write(
            source.join("package.json"),
            serde_json::to_vec(&json!({
                "schema_version":1, "backend":"ascend",
                "plan":{"file":"model.json", "sha256":digest}
            }))
            .unwrap(),
        )
        .unwrap();
        let package = reseal(&source);
        let path = root.join(format!("native-{index}.tar.xz"));
        archive(&package, &path, true);
        let cache = root.join("installed");
        let error = install(&path, &cache).unwrap_err();
        assert!(error.contains(if index == 0 {
            "sha256 mismatch"
        } else {
            "40-layer TP8"
        }));
        assert_empty(&cache);
        fs::rename(package, &source).unwrap();
    }
}

#[test]
fn roundtrip_xz_and_gzip_and_duplicate_install() {
    for xz in [true, false] {
        let temp = tempfile::tempdir().unwrap();
        let package = fixture(temp.path());
        let archive_path = temp.path().join("package.archive");
        archive(&package, &archive_path, xz);
        let cache = temp.path().join("cache");
        let result = install(&archive_path, &cache).unwrap();
        assert_eq!(result.path.file_name(), package.file_name());
        assert_eq!(
            fs::read(result.path.join("bindings.json")).unwrap(),
            fs::read(package.join("bindings.json")).unwrap()
        );
        assert!(
            install(&archive_path, &cache)
                .unwrap_err()
                .contains("already installed")
        );
        assert_eq!(fs::read_dir(&cache).unwrap().count(), 1);
        assert_eq!(
            fs::read(result.path.join("bindings.json")).unwrap(),
            fs::read(package.join("bindings.json")).unwrap()
        );
    }
}

#[test]
fn failed_validation_never_publishes() {
    for corruption in [
        "manifest",
        "bindings",
        "bundle",
        "schema",
        "catalog",
        "target",
        "registry",
        "binding_path",
        "tensor",
        "conflicting_hash",
    ] {
        let temp = tempfile::tempdir().unwrap();
        let mut package = fixture(temp.path());
        match corruption {
            "manifest" => fs::write(package.join("package.json"), b"{}").unwrap(),
            "bindings" => fs::write(package.join("bindings.json"), b"corrupt").unwrap(),
            "bundle" => fs::write(package.join("assets.safetensors"), b"corrupt").unwrap(),
            "registry" => {
                fs::write(package.join("bindings.json"), b"{}").unwrap();
                package =
                    edit_manifest(&package, |m| m["bindings"]["sha256"] = json!(sha256(b"{}")));
            }
            _ => {
                package = edit_manifest(&package, |m| match corruption {
                    "schema" => m["schema_version"] = json!(1),
                    "binding_path" => m["bindings"]["file"] = json!("../bindings.json"),
                    "catalog" => m["catalog"]["definitions"][0]["module"] = json!(99),
                    "target" => m["target"] = json!("sm_90"),
                    "tensor" => m["catalog"]["assets"][1]["tensor"] = json!("missing"),
                    "conflicting_hash" => {
                        let mut other = m["catalog"]["assets"][0].clone();
                        other["sha256"] = json!("0".repeat(64));
                        m["catalog"]["assets"].as_array_mut().unwrap().push(other);
                    }
                    _ => unreachable!(),
                })
            }
        }
        let path = temp.path().join("bad.tar.xz");
        archive(&package, &path, true);
        let cache = temp.path().join("cache");
        assert!(install(&path, &cache).is_err(), "{corruption}");
        assert_empty(&cache);
    }
}

#[test]
fn archive_paths_links_and_duplicates_are_rejected() {
    let digest = "a".repeat(64);
    for (path, kind, error) in [
        (
            format!("{digest}/../outside"),
            tar::EntryType::Regular,
            "Unsafe archive path",
        ),
        (
            format!("/{digest}/outside"),
            tar::EntryType::Regular,
            "Unsafe archive path",
        ),
        (
            format!("{digest}/link"),
            tar::EntryType::Symlink,
            "unique regular files",
        ),
        (
            format!("{digest}/link"),
            tar::EntryType::Link,
            "unique regular files",
        ),
        (
            format!("{digest}/fifo"),
            tar::EntryType::Fifo,
            "unique regular files",
        ),
        (
            format!("{digest}/file"),
            tar::EntryType::Regular,
            "unique regular files",
        ),
        (
            format!("{}/file", "b".repeat(64)),
            tar::EntryType::Regular,
            "Expected one package directory",
        ),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let mut tar = tar::Builder::new(Vec::new());
        for name in [format!("{digest}/file"), path] {
            let mut header = tar::Header::new_gnu();
            // Deliberately bypass tar-rs path validation to construct hostile input.
            header.as_mut_bytes()[..name.len()].copy_from_slice(name.as_bytes());
            header.set_mode(0o644);
            header.set_entry_type(kind);
            header.set_size(0);
            header.set_cksum();
            tar.append(&header, &[][..]).unwrap();
        }
        let path = temp.path().join("bad.tar.xz");
        compress(&tar.into_inner().unwrap(), &path, true);
        let cache = temp.path().join("cache");
        assert!(install(&path, &cache).unwrap_err().contains(error));
        assert_empty(&cache);
        assert!(!temp.path().join("outside").exists());
    }
}

#[test]
fn truncated_compression_footer_is_rejected() {
    for xz in [true, false] {
        let temp = tempfile::tempdir().unwrap();
        let package = fixture(temp.path());
        let path = temp.path().join("truncated.archive");
        archive(&package, &path, xz);
        let mut raw = fs::read(&path).unwrap();
        raw.truncate(raw.len() - 6);
        fs::write(&path, raw).unwrap();
        let cache = temp.path().join("cache");
        assert!(install(&path, &cache).is_err());
        assert_empty(&cache);
    }
}

#[test]
fn restrictive_directory_modes_do_not_prevent_cleanup() {
    let temp = tempfile::tempdir().unwrap();
    let mut tar = tar::Builder::new(Vec::new());
    let mut header = tar::Header::new_gnu();
    header.set_mode(0);
    header.set_entry_type(tar::EntryType::Directory);
    header.set_size(0);
    header.set_cksum();
    tar.append_data(&mut header, "a".repeat(64), &[][..])
        .unwrap();
    let path = temp.path().join("bad.tar.xz");
    compress(&tar.into_inner().unwrap(), &path, true);
    let cache = temp.path().join("cache");
    assert!(install(&path, &cache).is_err());
    assert_empty(&cache);
}

#[test]
fn concurrent_installs_publish_once() {
    let temp = tempfile::tempdir().unwrap();
    let package = fixture(temp.path());
    let path = temp.path().join("package.tar.xz");
    archive(&package, &path, true);
    let cache = temp.path().join("cache");
    std::thread::scope(|s| {
        let first = s.spawn(|| install(&path, &cache));
        let second = s.spawn(|| install(&path, &cache));
        let outcomes = [first.join().unwrap(), second.join().unwrap()];
        assert_eq!(outcomes.iter().filter(|r| r.is_ok()).count(), 1);
        assert!(
            outcomes
                .iter()
                .find_map(|r| r.as_ref().err())
                .unwrap()
                .contains("already installed")
        );
    });
    assert_eq!(fs::read_dir(cache).unwrap().count(), 1);
}

#[test]
fn multithreaded_block_xz_archive_installs_cleanly() {
    let temp = tempfile::tempdir().unwrap();
    let package = fixture(temp.path());
    let mut tar = tar::Builder::new(Vec::new());
    tar.append_dir_all(package.file_name().unwrap(), &package)
        .unwrap();
    let raw_tar = tar.into_inner().unwrap();
    let mut child = match std::process::Command::new("xz")
        .args(["-c", "-6", "-T2", "--block-size=16MiB"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => panic!("failed to run xz: {error}"),
    };
    child.stdin.take().unwrap().write_all(&raw_tar).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "xz failed: {:?}", output.status);
    let archive_path = temp.path().join("package.tar.xz");
    fs::write(&archive_path, output.stdout).unwrap();
    let cache = temp.path().join("cache");
    let installed = install(&archive_path, &cache).unwrap();
    assert_eq!(installed.path, cache.join(&installed.digest));
    assert!(installed.path.join("package.json").is_file());
}
