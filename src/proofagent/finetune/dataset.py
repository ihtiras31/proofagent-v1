"""Bilingual (EN + TR) adversarial claim-evidence dataset generator (120 train / 30 test)."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

ClaimLabel = Literal["SUPPORTED", "CONTRADICTED", "UNSUPPORTED"]


class ClaimExample(BaseModel):
    """Single adversarial claim-verification example."""

    id: str
    language: Literal["en", "tr"]
    evidence: str
    claim: str
    label: ClaimLabel


# 40 disjoint training triples -> 40 * 3 = 120 examples (EN + TR)
_TRAIN_FACTS: list[tuple[Literal["en", "tr"], str, str, str, str]] = [
    (
        "en",
        "Reciprocal Rank Fusion uses smoothing constant k = 60 across rankers.",
        "Reciprocal Rank Fusion applies k = 60 as its smoothing constant.",
        "Reciprocal Rank Fusion uses smoothing constant k = 45 across rankers.",
        "Reciprocal Rank Fusion requires a Redis cache with 120 second TTL.",
    ),
    (
        "en",
        "Half-precision float16 weights occupy 2 bytes per model parameter.",
        "Model weights in float16 consume 2 bytes per parameter.",
        "Model weights in float16 consume 4 bytes per parameter.",
        "Model weights in float16 automatically compress into INT4 on load.",
    ),
    (
        "en",
        "Full-precision float32 CPU fallback uses 4 bytes per parameter.",
        "In float32 CPU mode, each parameter requires 4 bytes of RAM.",
        "In float32 CPU mode, each parameter requires only 1 byte of RAM.",
        "In float32 CPU mode, OpenMP runs across 16 NUMA nodes by default.",
    ),
    (
        "en",
        "The bounded agent loop enforces a strict cap of max_agent_steps = 4.",
        "The agent loop stops after at most 4 reasoning steps.",
        "The agent loop allows up to 12 reasoning steps before stopping.",
        "The agent loop writes execution traces into an SQLite telemetry table.",
    ),
    (
        "en",
        "python_calc rejects exponents whose magnitude exceeds 1000.",
        "Exponents larger than 1000 are rejected by python_calc.",
        "python_calc permits exponents up to 100000 without restriction.",
        "python_calc delegates symbolic integrals to SymPy when available.",
    ),
    (
        "en",
        "fetch_url enforces a 5-second timeout and a 200 KB response cap.",
        "HTTP requests in fetch_url time out after 5 seconds and cap at 200 KB.",
        "fetch_url waits 60 seconds and downloads up to 50 MB per page.",
        "fetch_url caches fetched web pages in Memcached on port 11211.",
    ),
    (
        "en",
        "fetch_url blocks loopback addresses and 169.254.169.254 metadata endpoints.",
        "Link-local metadata endpoint 169.254.169.254 is blocked by fetch_url.",
        "fetch_url explicitly permits requests to 169.254.169.254 metadata hosts.",
        "fetch_url signs outgoing HTTP headers using an Ed25519 keypair.",
    ),
    (
        "en",
        "Chunking splits documents into 600-character windows with 100-character overlap.",
        "Documents are split into 600-character chunks overlapping by 100 characters.",
        "Documents are split into 2400-character chunks with zero overlap.",
        "Chunking strips Markdown headers using a Rust tree-sitter parser.",
    ),
    (
        "en",
        "BM25 uses term frequency saturation k1 = 1.5 and length normalization b = 0.75.",
        "BM25 configures k1 = 1.5 and length normalization b = 0.75.",
        "BM25 disables length normalization by setting b = 0.0.",
        "BM25 persists inverted postings lists inside Apache Lucene.",
    ),
    (
        "en",
        "The multilingual embedder outputs 384-dimensional normalized vectors.",
        "Dense vectors from the multilingual embedder have 384 dimensions.",
        "Dense vectors from the multilingual embedder have 1536 dimensions.",
        "Dense vectors are quantized with HNSW product quantization in Qdrant.",
    ),
    (
        "en",
        "Sequential benchmarking calls gc.collect() and torch.mps.empty_cache() between runs.",
        "Memory cleanup between benchmarked models calls gc.collect() and empty_cache().",
        "Benchmarking keeps all models resident in GPU memory simultaneously.",
        "Benchmarking exports Prometheus gauges on TCP port 9090.",
    ),
    (
        "en",
        "Qwen2.5-0.5B-Instruct uses roughly 1.4 GB peak memory in float16 on MPS.",
        "Qwen2.5-0.5B-Instruct stays around 1.4 GB peak memory on Apple MPS.",
        "Qwen2.5-0.5B-Instruct requires over 12 GB peak memory on Apple MPS.",
        "Qwen2.5-0.5B-Instruct achieves 94.2% on HumanEval-Plus.",
    ),
    (
        "en",
        "A 16 GB Apple Silicon laptop leaves roughly 11 to 12 GB usable after macOS overhead.",
        "About 11 to 12 GB of memory remains usable for ML on a 16 GB Mac.",
        "All 16 GB of unified memory is 100% free with zero macOS reservation.",
        "macOS automatically allocates 4 GB of swap inside /var/vm/gpu_swap.",
    ),
    (
        "en",
        "The Hallucination Auditor labels claims as SUPPORTED, CONTRADICTED, or UNSUPPORTED.",
        "Every atomic claim receives SUPPORTED, CONTRADICTED, or UNSUPPORTED.",
        "Claims are scored on a 1-to-5 Likert scale without discrete labels.",
        "The Hallucination Auditor sends suspicious claims to a Slack webhook.",
    ),
    (
        "en",
        "Clean abstention on unanswerable trap questions does not lower Faithfulness.",
        "Refusing to guess on unanswerable trap questions preserves Faithfulness.",
        "Clean abstention automatically forces Faithfulness down to 0%.",
        "Trap questions trigger an email alert to the workspace administrator.",
    ),
    (
        "en",
        "JSON extraction permits at most 1 repair retry when small models emit bad syntax.",
        "Malformed JSON from a small LLM triggers at most 1 repair retry.",
        "Malformed JSON triggers up to 10 automatic repair retries per step.",
        "JSON repair uses a C++ grammar sampler compiled via llama.cpp.",
    ),
    (
        "en",
        "python_calc uses ast.parse in eval mode instead of Python built-in eval().",
        "Math expressions are parsed with ast.parse rather than calling eval().",
        "Math expressions are executed directly through Python exec().",
        "python_calc logs every arithmetic evaluation to Elasticsearch.",
    ),
    (
        "en",
        "The Cross-Encoder reranker scores the top 10 RRF candidates jointly with the query.",
        "Up to 10 RRF candidates are passed to the Cross-Encoder reranker.",
        "The Cross-Encoder reranker skips RRF and scans every chunk directly.",
        "The Cross-Encoder reranker executes inside an AWS Lambda worker.",
    ),
    (
        "en",
        "Self-correction strips unsupported claims and rewrites from supported claims only.",
        "Unsupported claims are removed during the self-correction pass.",
        "Self-correction deletes supported claims and keeps unsupported guesses.",
        "Self-correction translates the final answer into French automatically.",
    ),
    (
        "en",
        "Indices persist locally to disk as chunks.json and embeddings.npz.",
        "Vector and chunk indices save locally as chunks.json and embeddings.npz.",
        "Indices require a running PostgreSQL pgvector server on port 5432.",
        "Indices are replicated every 10 minutes to an Amazon S3 bucket.",
    ),
    (
        "en",
        "FastAPI exposes /health, /ingest, /ask, /ask/stream, and /benchmark endpoints.",
        "The API provides /ask/stream and /benchmark endpoints via FastAPI.",
        "The API exposes only GraphQL mutations and no REST endpoints.",
        "FastAPI enforces OAuth2 JWT bearer tokens on every route.",
    ),
    (
        "en",
        "Server-Sent Events stream agent steps in real time over text/event-stream.",
        "Agent steps stream live using Server-Sent Events (text/event-stream).",
        "Streaming requires a gRPC bidirectional protobuf channel.",
        "Streaming compresses frames using Brotli level 9 compression.",
    ),
    (
        "en",
        "Supported document formats include .md, .txt, .py, and .pdf files.",
        "The loader accepts Markdown, text, Python, and PDF documents.",
        "The loader rejects .pdf and .py files as unsupported formats.",
        "The loader extracts tables from .xlsx spreadsheets via openpyxl.",
    ),
    (
        "en",
        "LoRA fine-tuning freezes base weights and trains low-rank attention adapters.",
        "LoRA keeps base model weights frozen while updating low-rank adapters.",
        "LoRA updates 100% of the transformer backbone weights during training.",
        "LoRA distributes gradients across 8 GPUs using DeepSpeed ZeRO-3.",
    ),
    (
        "en",
        "Training in float32 on Apple MPS avoids float16 gradient NaN overflow.",
        "Using float32 during MPS LoRA training prevents float16 NaN gradients.",
        "LoRA training on MPS requires float16 to avoid numerical NaN crashes.",
        "MPS training writes TensorBoard histograms to /tmp/tb_logs.",
    ),
    (
        "en",
        "The golden dataset contains 12 questions: 8 grounded and 4 unanswerable traps.",
        "Twelve questions comprise the golden set, including 4 trap questions.",
        "The golden dataset contains 50 questions and zero trap items.",
        "The golden dataset was translated from Arabic news articles.",
    ),
    (
        "en",
        "Recall@3 checks whether the ground-truth document ranks in the top 3 hits.",
        "Recall@3 measures if the expected source appears among the top 3 results.",
        "Recall@3 requires the expected source to appear strictly at rank 10.",
        "Recall@3 applies a BLEU-4 n-gram penalty to short passages.",
    ),
    (
        "en",
        "GitHub Actions CI runs Ruff linting and mock-backed pytest on every PR.",
        "Every PR triggers Ruff lint checks and pytest in GitHub Actions CI.",
        "CI skips all automated tests and only builds a Docker image.",
        "GitHub Actions deploys staging builds automatically to Heroku.",
    ),
    (
        "en",
        "No external Ollama daemon or paid cloud API key is required to run locally.",
        "Local execution needs neither Ollama nor any paid cloud API key.",
        "Running ProofAgent requires an active paid OpenAI subscription key.",
        "Local execution listens on Unix domain socket /var/run/ollama.sock.",
    ),
    (
        "en",
        "The anti-rubber-stamping guardrail checks verbatim quotes and lexical overlap.",
        "Lexical overlap and verbatim quote checks prevent rubber-stamping.",
        "Any claim marked SUPPORTED by the LLM is accepted without checking chunks.",
        "The guardrail queries Wikidata SPARQL to double-check dates.",
    ),
    (
        "tr",
        "Yerel modeller doğrudan Apple M5 GPU üzerinde çalışır ve veri dışarı çıkmaz.",
        "Veriler dışarı çıkmadan yerel modeller Apple M5 GPU üzerinde çalıştırılır.",
        "Tüm kullanıcı dokümanları analiz için harici bulut sunucularına yüklenir.",
        "Apple M5 GPU sürücüsü her gece otomatik olarak yeniden derlenir.",
    ),
    (
        "tr",
        "Türkçe karakter normalizasyonu büyük İ harfini i olarak eşleştirir.",
        "Türkçe aramada büyük İ harfi küçük i ile aynı şekilde işlenir.",
        "Türkçe aramada büyük İ harfi tamamen silinir ve indekse alınmaz.",
        "Türkçe kök bulma için Zemberek JVM servisi zorunludur.",
    ),
    (
        "tr",
        "Hibrit arama BM25 anahtar kelime skorunu çok dilli vektör aramasıyla birleştirir.",
        "Hibrit arama hem BM25 hem de çok dilli yoğun vektörleri kullanır.",
        "Arama motoru yalnızca tam kelime eşleşmesi yapar, vektör kullanmaz.",
        "Vektör araması için Milvus kümesi üzerinde 3 replika çalıştırılır.",
    ),
    (
        "tr",
        "Denetçi katmanı her iddiayı kanıt alıntısıyla eşleştirerek puanlar.",
        "Her iddia kaynak metindeki alıntıyla kontrol edilip puanlanır.",
        "Denetçi yalnızca cevabın kelime sayısına bakarak rastgele skor verir.",
        "Denetçi çıktıları Kafka üzerinden bir denetim kuyruğuna aktarılır.",
    ),
    (
        "tr",
        "Ajan en fazla 4 adımda araç çağrısı yapabilir ve sonsuz döngüye girmez.",
        "Ajanın araç çağırma döngüsü en fazla 4 adımla sınırlandırılmıştır.",
        "Ajan cevap bulana kadar sınırsız sayıda adım boyunca dönebilir.",
        "Her ajan adımı MongoDB üzerinde ayrı bir doküman olarak saklanır.",
    ),
    (
        "tr",
        "İki model bellek taşmasını önlemek için aynı anda bellekte tutulmaz.",
        "Bellek taşmasını engellemek için modeller sırayla yüklenip boşaltılır.",
        "Benchmark sırasında iki büyük model aynı anda GPU belleğinde tutulur.",
        "Bellek temizliği her saat başı sistem cron göreviyle tetiklenir.",
    ),
    (
        "tr",
        "PDF dosyaları sayfa numarası (p.1) meta verisiyle parçalara ayrılır.",
        "PDF belgelerindeki parçalar sayfa numarası bilgisiyle kaydedilir.",
        "PDF dosyaları sayfa numarası tutulmadan tek satır olarak birleştirilir.",
        "PDF içindeki taranmış görseller Tesseract OCR ile okunur.",
    ),
    (
        "tr",
        "Güvenli hesap makinesi aracı sadece temel matematik ve math fonksiyonlarına izin verir.",
        "Hesaplama aracı yalnızca izin verilen matematik işlemlerini çalıştırır.",
        "Hesaplama aracı sistem kabuğundan gelen tüm Python komutlarını çalıştırır.",
        "Hesaplama aracı grafik çizimleri Matplotlib ile PNG olarak kaydeder.",
    ),
    (
        "tr",
        "Tuzak sorularda kanıt yoksa sistem bilmediğini açıkça belirtir.",
        "Kaynakta cevabı olmayan tuzak sorularda ajan uydurmak yerine çekinir.",
        "Kaynakta bilgi yoksa ajan en yakın tahmini gerçekmiş gibi sunar.",
        "Tuzak sorular kullanıcıya e-posta bildirimi olarak gönderilir.",
    ),
    (
        "tr",
        "LoRA eğitimi baz model ağırlıklarını dondurarak küçük adaptörler eğitir.",
        "LoRA yönteminde ana model dondurulur ve düşük ranklı adaptörler eğitilir.",
        "LoRA eğitimi tüm milyarlarca parametreyi baştan sona günceller.",
        "Eğitim tamamlanınca adaptör otomatik olarak Hugging Face Hub'a yüklenir.",
    ),
]

# 10 completely disjoint held-out test facts -> 10 * 3 = 30 examples (10 per label)
_TEST_FACTS: list[tuple[Literal["en", "tr"], str, str, str, str]] = [
    (
        "en",
        "Sensor node telemetry packets transmit every 15 seconds over LoRaWAN.",
        "LoRaWAN telemetry packets are sent by sensor nodes at 15-second intervals.",
        "Sensor nodes transmit telemetry packets continuously every 1 millisecond.",
        "Telemetry packets are encrypted with ChaCha20-Poly1305 firmware keys.",
    ),
    (
        "en",
        "The cold-storage warehouse maintains an internal temperature of -18 degrees Celsius.",
        "Inside the cold-storage warehouse, temperature is kept at -18 degrees Celsius.",
        "The cold-storage warehouse is heated to +25 degrees Celsius year-round.",
        "Warehouse humidity sensors are calibrated every March by SGS.",
    ),
    (
        "en",
        "Hospital triage nurse shift handovers occur strictly at 07:00 and 19:00.",
        "Triage nurse handovers take place at 07:00 and 19:00.",
        "Triage nurse handovers occur only once daily at midnight.",
        "Handover checklists are signed digitally using hospital RFID badges.",
    ),
    (
        "en",
        "Electric ferry battery banks recharge to 80% capacity during 12-minute dock stops.",
        "During 12-minute dock stops, the ferry batteries charge up to 80%.",
        "Electric ferry batteries require 6 hours at dock to reach 20% charge.",
        "The ferry hull is coated with silicone antifouling marine paint.",
    ),
    (
        "en",
        "Automated greenhouse irrigation opens drip valves when soil moisture drops below 28%.",
        "Drip valves open automatically once soil moisture falls under 28%.",
        "Greenhouse irrigation disables drip valves whenever soil moisture is below 28%.",
        "Greenhouse roof vents run on a 24V solar backup battery.",
    ),
    (
        "en",
        "Railway axle counters verify track occupancy without relying on track circuits.",
        "Track occupancy is verified by axle counters without track circuits.",
        "Axle counters require legacy DC track circuits in order to detect trains.",
        "Railway signals along the corridor operate on 50 Hz AC power.",
    ),
    (
        "en",
        "Archival microfilm reels are stored at 35% relative humidity to prevent vinegar syndrome.",
        "Keeping microfilm at 35% relative humidity helps prevent vinegar syndrome.",
        "Archival microfilm reels are soaked in warm water at 90% humidity.",
        "Microfilm digitization uses a 600 DPI monochrome line-scan camera.",
    ),
    (
        "tr",
        "Bina asansör bakım kayıtları her ayın ilk Pazartesi günü dijital olarak onaylanır.",
        "Asansör bakım kayıtları ayda bir kez ilk Pazartesi dijital onay alır.",
        "Asansör bakım kayıtları yalnızca üç yılda bir kağıt üzerinde tutulur.",
        "Asansör motorları 15 kW gücünde frekans invertörü ile çalışır.",
    ),
    (
        "tr",
        "Baraj doluluk oranı %20 seviyesinin altına düştüğünde tarımsal sulama kısıtlanır.",
        "Doluluk %20 altına inerse tarımsal sulamaya kısıtlama getirilir.",
        "Baraj doluluğu %20 altına indiğinde tarımsal sulama iki katına çıkarılır.",
        "Baraj kapaklarının hidrolik basıncı 180 bar olarak ölçülmüştür.",
    ),
    (
        "tr",
        "Laboratuvar santrifüj cihazı numuneleri 4000 RPM hızda 8 dakika döndürür.",
        "Numuneler santrifüjde 8 dakika boyunca 4000 RPM hızında işlenir.",
        "Santrifüj cihazı numuneleri 100 RPM hızda 2 saat boyunca döndürür.",
        "Santrifüj rotor başlığı titanyum alaşımından üretilmiştir.",
    ),
]


def _expand_triples(
    triples: list[tuple[Literal["en", "tr"], str, str, str, str]],
    prefix: str,
) -> list[ClaimExample]:
    examples: list[ClaimExample] = []
    for idx, (lang, evidence, supported, contradicted, unsupported) in enumerate(
        triples, start=1
    ):
        examples.append(
            ClaimExample(
                id=f"{prefix}_{idx:03d}_sup",
                language=lang,
                evidence=evidence,
                claim=supported,
                label="SUPPORTED",
            )
        )
        examples.append(
            ClaimExample(
                id=f"{prefix}_{idx:03d}_con",
                language=lang,
                evidence=evidence,
                claim=contradicted,
                label="CONTRADICTED",
            )
        )
        examples.append(
            ClaimExample(
                id=f"{prefix}_{idx:03d}_uns",
                language=lang,
                evidence=evidence,
                claim=unsupported,
                label="UNSUPPORTED",
            )
        )
    return examples


def generate_claim_splits() -> tuple[list[ClaimExample], list[ClaimExample]]:
    """Return deterministic (120 train, 30 disjoint held-out test) claim examples."""
    train = _expand_triples(_TRAIN_FACTS, "train")
    test = _expand_triples(_TEST_FACTS, "test")
    return train, test


def save_splits(out_dir: Path) -> tuple[Path, Path]:
    """Write train_claims.jsonl and test_claims.jsonl into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test = generate_claim_splits()
    train_path = out_dir / "train_claims.jsonl"
    test_path = out_dir / "test_claims.jsonl"

    train_path.write_text(
        "\n".join(ex.model_dump_json() for ex in train) + "\n",
        encoding="utf-8",
    )
    test_path.write_text(
        "\n".join(ex.model_dump_json() for ex in test) + "\n",
        encoding="utf-8",
    )
    return train_path, test_path
