use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

use futures_util::StreamExt;
use sha2::{Digest, Sha256};

use crate::config::{DownloadArgs, default_weights_dir};

const DEFAULT_STRATA_BASE: &str =
    "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main";
const DEFAULT_TOKENIZER_BASE: &str =
    "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/e45bb9529f2e6c3f4c2c91984926a3e1619f296d";

struct WeightItem {
    name: &'static str,
    url: String,
    expected_bytes: u64,
    expected_sha256: &'static str,
}

fn build_items(args: &DownloadArgs) -> Vec<WeightItem> {
    let strata_base =
        std::env::var("QWEN4_STRATA_BASE").unwrap_or_else(|_| DEFAULT_STRATA_BASE.to_string());
    let tok_base = std::env::var("QWEN4_TOKENIZER_BASE")
        .unwrap_or_else(|_| DEFAULT_TOKENIZER_BASE.to_string());

    let mut items = Vec::new();
    match args.tier.as_str() {
        "balanced" => items.push(WeightItem {
            name: "Qwen4-35B-A3B-Balanced-v3.strata",
            url: format!("{strata_base}/Qwen4-35B-A3B-Balanced-v3.strata"),
            expected_bytes: 24_869_666_816,
            expected_sha256: "ee776ee9d5603d0c61d8242e536235c908ba99a582a9f1a7527a0044216a8044",
        }),
        _ => items.push(WeightItem {
            name: "Qwen4-35B-A3B-Compact-v3.strata",
            url: format!("{strata_base}/Qwen4-35B-A3B-Compact-v3.strata"),
            expected_bytes: 15_262_613_504,
            expected_sha256: "8719b8a8062958b26345759020c6f72317ef1a1acd83df2387ca032cf226cbf7",
        }),
    }

    match args.ple.as_str() {
        "q8" => items.push(WeightItem {
            name: "Qwen4-35B-A3B-PLE-Q8_0.gguf",
            url: format!("{strata_base}/Qwen4-35B-A3B-PLE-Q8_0.gguf"),
            expected_bytes: 21_760_423_792,
            expected_sha256: "d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56",
        }),
        _ => items.push(WeightItem {
            name: "Qwen4-35B-A3B-PLE-Q4.gguf",
            url: format!("{strata_base}/Qwen4-35B-A3B-PLE-Q4.gguf"),
            expected_bytes: 11_520_226_288,
            expected_sha256: "2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60",
        }),
    }

    if !args.no_mtp {
        items.push(WeightItem {
            name: "Qwen4-35B-A3B-MTP.strata",
            url: format!("{strata_base}/Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata"),
            expected_bytes: 375_226_368,
            expected_sha256: "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248",
        });
    }

    if !args.no_vision {
        items.push(WeightItem {
            name: "Qwen4-35B-A3B-Vision.strata",
            url: format!("{strata_base}/Qwen4-35B-A3B-Vision.strata"),
            expected_bytes: 893_190_144,
            expected_sha256: "950cf1924f70cc7022d77a8608e2530441c877c4668095571392ded39f2005b0",
        });
    }

    items.push(WeightItem {
        name: "tokenizer.json",
        url: format!("{tok_base}/tokenizer.json"),
        expected_bytes: 13_305_274,
        expected_sha256: "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    });

    items
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn verify_sha(path: &Path, expected: &str) -> Result<(), String> {
    let got = sha256_file(path)?;
    if got != expected {
        return Err(format!(
            "SHA-256 mismatch for {} (got {got}, expected {expected})",
            path.display()
        ));
    }
    Ok(())
}

pub async fn run_download_weights(args: DownloadArgs) -> Result<(), String> {
    let target_dir = args.target_dir.clone().unwrap_or_else(default_weights_dir);
    let items = build_items(&args);

    if args.dry_run {
        println!("Target directory: {}", target_dir.display());
        for item in &items {
            println!(
                "  {:<34} {:>12} bytes  sha256={}\n    <- {}",
                item.name, item.expected_bytes, item.expected_sha256, item.url
            );
        }
        return Ok(());
    }

    std::fs::create_dir_all(&target_dir)
        .map_err(|e| format!("Failed to create {}: {e}", target_dir.display()))?;

    let hf_token = std::env::var("HF_TOKEN").ok().filter(|s| !s.is_empty());
    let client = reqwest::Client::builder()
        .user_agent(format!("chardx/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("Failed to build HTTP client: {e}"))?;

    for item in &items {
        let dst = target_dir.join(item.name);
        let part = target_dir.join(format!("{}.part", item.name));

        if dst.is_file() {
            let cur_bytes = std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
            if cur_bytes == item.expected_bytes {
                if args.skip_verify {
                    println!("[skip] {} (exact size match)", item.name);
                    continue;
                }
                println!("[verify] {} ...", item.name);
                if verify_sha(&dst, item.expected_sha256).is_ok() {
                    println!("[ok] {}", item.name);
                    continue;
                }
                eprintln!("[warn] {} failed SHA-256 check; re-downloading", item.name);
                let _ = std::fs::remove_file(&dst);
            } else {
                eprintln!(
                    "[warn] {} size mismatch ({cur_bytes} != {}); re-downloading",
                    item.name, item.expected_bytes
                );
                let _ = std::fs::remove_file(&dst);
            }
        }

        if let Some(copy_dir) = &args.copy_from {
            let src = copy_dir.join(item.name);
            if src.is_file() {
                let src_bytes = std::fs::metadata(&src).map(|m| m.len()).unwrap_or(0);
                if src_bytes == item.expected_bytes {
                    println!("[copy] {} <- {}", item.name, src.display());
                    std::fs::copy(&src, &part)
                        .map_err(|e| format!("copy {} -> {}: {e}", src.display(), part.display()))?;
                    if !args.skip_verify {
                        println!("[verify] {} ...", item.name);
                        verify_sha(&part, item.expected_sha256)?;
                    }
                    std::fs::rename(&part, &dst)
                        .map_err(|e| format!("rename {}: {e}", dst.display()))?;
                    println!("[ok] {}", item.name);
                    continue;
                }
            }
        }

        let mut existing = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if existing > item.expected_bytes {
            let _ = std::fs::remove_file(&part);
            existing = 0;
        }

        println!(
            "[download] {} ({:.2} MiB){}",
            item.name,
            (item.expected_bytes as f64) / (1024.0 * 1024.0),
            if existing > 0 {
                format!(" resuming at {:.2} MiB", (existing as f64) / (1024.0 * 1024.0))
            } else {
                String::new()
            }
        );

        if existing < item.expected_bytes {
            let mut req = client.get(&item.url);
            if let Some(tok) = &hf_token {
                req = req.bearer_auth(tok);
            }
            if existing > 0 {
                req = req.header(reqwest::header::RANGE, format!("bytes={existing}-"));
            }
            let resp = req
                .send()
                .await
                .map_err(|e| format!("GET {}: {e}", item.url))?;
            let status = resp.status();
            if !status.is_success() {
                return Err(format!("GET {} returned HTTP {status}", item.url));
            }

            let mut file = if existing > 0 && status == reqwest::StatusCode::PARTIAL_CONTENT {
                OpenOptions::new()
                    .append(true)
                    .open(&part)
                    .map_err(|e| format!("open append {}: {e}", part.display()))?
            } else {
                existing = 0;
                File::create(&part).map_err(|e| format!("create {}: {e}", part.display()))?
            };

            let mut downloaded = existing;
            let t0 = Instant::now();
            let mut last_print = Instant::now();
            let mut stream = resp.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let bytes = chunk.map_err(|e| format!("stream {}: {e}", item.name))?;
                file.write_all(&bytes)
                    .map_err(|e| format!("write {}: {e}", part.display()))?;
                downloaded += bytes.len() as u64;
                if last_print.elapsed().as_millis() >= 200 || downloaded >= item.expected_bytes {
                    last_print = Instant::now();
                    let pct = (downloaded as f64) / (item.expected_bytes.max(1) as f64) * 100.0;
                    let mbps = ((downloaded.saturating_sub(existing)) as f64)
                        / (1024.0 * 1024.0)
                        / t0.elapsed().as_secs_f64().max(0.01);
                    eprint!(
                        "\r  {:<34} {:5.1}%  {:7.1}/{:.1} MiB  {:5.1} MiB/s",
                        item.name,
                        pct,
                        (downloaded as f64) / (1024.0 * 1024.0),
                        (item.expected_bytes as f64) / (1024.0 * 1024.0),
                        mbps
                    );
                }
            }
            eprintln!();
        }

        let got_bytes = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if got_bytes != item.expected_bytes {
            return Err(format!(
                "size mismatch for {} (got {got_bytes}, expected {})",
                item.name, item.expected_bytes
            ));
        }
        if !args.skip_verify {
            println!("[verify] {} ...", item.name);
            verify_sha(&part, item.expected_sha256)?;
        }
        std::fs::rename(&part, &dst).map_err(|e| format!("rename {}: {e}", dst.display()))?;
        println!("[ok] {}", item.name);
    }

    println!("All Qwen4 weights ready in {}", target_dir.display());
    Ok(())
}
