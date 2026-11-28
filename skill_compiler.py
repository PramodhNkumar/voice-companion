# Objective: Fetch YouTube transcript and compile <50KB JSON Skill File
import json
import re
from collections import Counter
from pathlib import Path
from youtube_transcript_api import YouTubeTranscriptApi

SKILLS_DIR = Path("skills")
SKILLS_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "have", "what", "your", "about",
    "there", "their", "which", "when", "where", "would", "could", "should", "will",
    "just", "like", "know", "here", "going", "right", "okay", "look", "make", "then",
    "them", "they", "some", "more", "into", "very", "also", "because", "really",
    "actually", "basically", "think", "want", "need", "take", "well", "mean", "good",
    "first", "second", "third", "thing", "things", "something", "anything", "everything",
    "going", "gonna", "wanna", "kind", "sort", "little", "much", "many", "even", "only",
    "back", "over", "after", "before", "being", "these", "those", "other", "another",
    "through", "between", "under", "again", "still", "never", "always", "every", "each",
    "does", "doing", "done", "didn", "doesn", "don", "can", "cant", "cannot", "isn",
    "aren", "wasn", "weren", "you", "are", "was", "were", "been", "has", "had", "not",
    "but", "for", "all", "any", "one", "two", "three", "four", "five", "see", "say",
    "said", "get", "got", "let", "put", "way", "now", "how", "why", "who", "its", "our",
    "out", "use", "using", "used", "call", "called", "give", "given", "find", "found",
    "show", "shown", "same", "different", "example", "number", "numbers", "point", "line",
    "part", "side", "time", "times", "case", "form", "write", "written", "talk", "talking",
}

STEM_HINTS = {
    "eigenvalue", "eigenvalues", "eigenvector", "eigenvectors", "matrix", "matrices",
    "determinant", "singular", "invertible", "transpose", "orthogonal", "orthonormal",
    "vector", "vectors", "subspace", "nullspace", "rank", "linear", "transformation",
    "derivative", "integral", "gradient", "jacobian", "hessian", "laplacian", "fourier",
    "algorithm", "complexity", "recursion", "entropy", "probability", "variance",
    "covariance", "distribution", "gaussian", "bayesian", "theorem", "lemma", "proof",
    "polynomial", "differential", "equation", "equations", "function", "manifold",
    "tensor", "scalar", "projection", "decomposition", "diagonal", "symmetric",
    "convergence", "divergence", "asymptotic", "optimization", "convex", "lagrangian",
    "circuit", "voltage", "current", "impedance", "capacitance", "inductance", "resistor",
    "thermodynamics", "enthalpy", "momentum", "velocity", "acceleration", "torque",
    "quantum", "hamiltonian", "wavefunction", "photon", "electron", "molecular", "catalyst",
}


def extract_video_id(youtube_url: str) -> str:
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
        r"embed\/([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, youtube_url)
        if match:
            return match.group(1)
    # Fallback if user passed a raw 11-char ID
    cleaned = youtube_url.strip()
    if len(cleaned) == 11:
        return cleaned
    raise ValueError(f"Could not extract YouTube video ID from: {youtube_url}")


def _fetch_transcript(video_id: str) -> list[dict]:
    """Supports both youtube-transcript-api v1.x and legacy v0.6.x."""
    try:
        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id, languages=["en", "en-IN", "en-US", "en-GB"])
        return [
            {"start": int(item.start), "duration": float(item.duration), "text": item.text}
            for item in fetched
        ]
    except AttributeError:
        raw = YouTubeTranscriptApi.get_transcript(video_id, languages=["en", "en-IN", "en-US", "en-GB"])
        return [
            {"start": int(item["start"]), "duration": float(item.get("duration", 2.0)), "text": item["text"]}
            for item in raw
        ]


def _extract_glossary(full_text: str, max_terms: int = 18) -> list[str]:
    words = re.findall(r"\b[a-zA-Z]{4,}\b", full_text.lower())
    counts = Counter(w for w in words if w not in STOPWORDS)

    # Boost known STEM terms and longer technical words
    scored = []
    for word, freq in counts.items():
        if freq < 2 and word not in STEM_HINTS:
            continue
        score = freq * (3.0 if word in STEM_HINTS else 1.0) * (1.2 if len(word) >= 8 else 1.0)
        scored.append((score, word))

    scored.sort(reverse=True)
    return [word for _, word in scored[:max_terms]]


def _build_chunks_and_map(raw_items: list[dict], chunk_sec: int = 30, map_sec: int = 180):
    chunks = []
    buf_text = []
    buf_start = raw_items[0]["start"] if raw_items else 0

    for item in raw_items:
        text = re.sub(r"\s+", " ", item["text"]).strip()
        if not text:
            continue
        if item["start"] - buf_start >= chunk_sec and buf_text:
            chunks.append({
                "start": buf_start,
                "end": item["start"],
                "text": " ".join(buf_text),
            })
            buf_start = item["start"]
            buf_text = [text]
        else:
            buf_text.append(text)

    if buf_text:
        last_end = raw_items[-1]["start"] + int(raw_items[-1].get("duration", 5))
        chunks.append({"start": buf_start, "end": last_end, "text": " ".join(buf_text)})

    # Build 3-minute concept_map summaries
    concept_map = []
    if chunks:
        window_start = chunks[0]["start"]
        window_texts = []
        for ch in chunks:
            if ch["start"] - window_start >= map_sec and window_texts:
                summary = " ".join(window_texts)[:160].strip() + "..."
                concept_map.append({"start": window_start, "end": ch["start"], "summary": summary})
                window_start = ch["start"]
                window_texts = [ch["text"]]
            else:
                window_texts.append(ch["text"])
        if window_texts:
            summary = " ".join(window_texts)[:160].strip() + "..."
            concept_map.append({"start": window_start, "end": chunks[-1]["end"], "summary": summary})

    return chunks, concept_map


def compile_skill(youtube_url: str) -> dict:
    """Fetches a YouTube transcript and compiles a <50 KB JSON Skill File."""
    video_id = extract_video_id(youtube_url)
    out_path = SKILLS_DIR / f"{video_id}.json"

    raw_items = _fetch_transcript(video_id)
    full_text = " ".join(item["text"] for item in raw_items)
    glossary_lock = _extract_glossary(full_text)
    chunks, concept_map = _build_chunks_and_map(raw_items)

    skill_data = {
        "video_id": video_id,
        "glossary_lock": glossary_lock,
        "concept_map": concept_map,
        "chunks": chunks,
    }

    # Enforce strict < 50 KB cap
    serialized = json.dumps(skill_data, ensure_ascii=False, separators=(",", ":"))
    while len(serialized.encode("utf-8")) > 49_000 and len(skill_data["chunks"]) > 10:
        skill_data["chunks"].pop()
        serialized = json.dumps(skill_data, ensure_ascii=False, separators=(",", ":"))

    out_path.write_text(serialized, encoding="utf-8")
    size_kb = round(len(serialized.encode("utf-8")) / 1024.0, 2)

    return {
        "video_id": video_id,
        "size_kb": size_kb,
        "glossary_lock": glossary_lock,
    }


def load_skill(video_id: str) -> dict:
    """Loads a compiled Skill File by video_id (falls back to sample_lecture.json)."""
    path = SKILLS_DIR / f"{video_id}.json"
    if not path.exists():
        path = SKILLS_DIR / "sample_lecture.json"
    if not path.exists():
        return {"video_id": video_id, "glossary_lock": [], "concept_map": [], "chunks": []}
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    # Quick standalone test on 3Blue1Brown's Eigenvectors & Eigenvalues lecture
    result = compile_skill("https://www.youtube.com/watch?v=PFDu9oVAE-g")
    print("Compiled Skill File:", json.dumps(result, indent=2))