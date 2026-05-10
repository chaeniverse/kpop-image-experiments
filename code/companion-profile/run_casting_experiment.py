"""
Companion profile 이미지 조합 실험 스크립트 (Vertex AI + gcloud auth)
- prompts/companion_profile/profile.py 의 build_companion_profile_prompt() 사용
- prompts/companion_profile/companion_profile_combinations_{block}.json 의 조합 실험
- region/range/run 을 argparse 로 받아 터미널별 병렬 실행 지원
- 조합당 1장 생성, PNG + HTML → {OUTPUT_BASE}/{folder}/ 에 저장
- 기본 OUTPUT_BASE: <output-base-dir>

사용 예:
    python code/companion-profile/run_casting_experiment.py --region "us-central1" --run 1 --block "sample"
    python code/companion-profile/run_casting_experiment.py --region "us-central1" --run 1 --block "sample" --range "1:25"
    python code/companion-profile/run_casting_experiment.py --region "us-central1" --run 1 --block "sample" --output-base "/path/to/other/dir"
"""

import os
import sys
import json
import time
import base64
import types
import argparse
import importlib.util
from pathlib import Path
from datetime import datetime
from io import BytesIO

import pandas as pd
from PIL import Image

import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig, Part

# ── 프로젝트 루트로 이동 ──
os.chdir(os.environ.get("AIDOL_AI_ROOT", "."))

# ── 허용 region 목록 ──
VERTEX_REGIONS = [
    "us-central1",
    "us-east4",
    "us-west1",
    "us-west4",
    "europe-west1",
    "europe-west4",
    "asia-northeast1",
]

# ── argparse ──
parser = argparse.ArgumentParser(description="Companion profile 이미지 조합 실험 (Vertex AI)")
parser.add_argument(
    "--region",
    default="us-central1",
    choices=VERTEX_REGIONS,
    help="시작 Vertex AI location (기본값: us-central1). 실패 시 다른 region으로 자동 순환.",
)
parser.add_argument(
    "--range",
    dest="range_str",
    default=None,
    help="실행할 조합 범위 (1-based, inclusive). 예: '1:20'. 생략 시 전체 조합 실행.",
)
parser.add_argument(
    "--run",
    type=int,
    required=True,
    help="실험 회차 번호 (정수). 저장 경로: experiments/casting-image/casting-run-{run}/",
)
parser.add_argument(
    "--block",
    required=True,
    help="대상 조합 블록 이름. companion_profile_combinations_{block}.json 을 로드. "
         "예: sample, ethnicity, hair_color, hair_style, eye_color, mood, skin_detail",
)
parser.add_argument(
    "--folder",
    default=None,
    help="출력 폴더명 직접 지정. 미지정 시 'casting-run-{run}'.",
)
parser.add_argument(
    "--combinations",
    default=None,
    help="combinations JSON 파일 경로 직접 지정. 미지정 시 --block 으로 자동 매칭.",
)
parser.add_argument(
    "--output-base",
    default="<output-base-dir>",
    help="결과를 저장할 베이스 경로. 기본값: Dropbox companion-profile/<date>. "
         "최종 출력 경로는 {output-base}/{folder}/ 형태.",
)
args = parser.parse_args()


def parse_range(s: str) -> tuple[int, int]:
    """'1:20' → (1, 20) (1-based, inclusive)"""
    parts = s.split(":")
    if len(parts) != 2:
        raise ValueError(f"--range must be 'START:END', got {s!r}")
    start, end = int(parts[0]), int(parts[1])
    if start < 1 or end < start:
        raise ValueError(f"invalid range: {s!r}")
    return start, end


REGION = args.region
RUN_NUMBER = args.run
BLOCK_NAME = args.block
FOLDER_NAME = args.folder if args.folder else f"casting-run-{RUN_NUMBER}"
RANGE_START: int | None = None
RANGE_END: int | None = None
if args.range_str:
    RANGE_START, RANGE_END = parse_range(args.range_str)

STAMP = datetime.now().strftime("%m%d-%H%M")
EXP_ID = FOLDER_NAME

print(f"실험 폴더: {FOLDER_NAME}")
print(f"블록: {BLOCK_NAME}")
print(f"Region: {REGION}")

# ── Vertex AI 초기화 (gcloud auth 인증 사용) ──
PROJECT_ID = os.environ["GOOGLE_CLOUD_PROJECT"]
MODEL_ID = os.environ.get("IMAGE_MODEL", "<image-generation-model>")

REGION_QUEUE = [REGION] + [r for r in VERTEX_REGIONS if r != REGION]
_current_region = {"name": None}
model: GenerativeModel | None = None


def switch_region(new_region: str) -> None:
    """vertexai를 해당 region으로 재초기화하고 모델을 재생성."""
    global model
    vertexai.init(project=PROJECT_ID, location=new_region)
    model = GenerativeModel(MODEL_ID)
    _current_region["name"] = new_region
    print(f"  >> region switched to: {new_region}")


switch_region(REGION)

# ── 출력 폴더 ({output-base}/{FOLDER_NAME}/ 하위) ──
OUTPUT_BASE = Path(args.output_base)
OUTPUT_DIR = OUTPUT_BASE / FOLDER_NAME
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Model: {MODEL_ID}")
print(f"Output: {OUTPUT_DIR}")

# ── companion_profile 모듈 로드 (aidol.prompts.* 네임스페이스 brigde) ──
def _load_module(name: str, path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

_aidol = types.ModuleType("aidol")
_aidol_prompts = types.ModuleType("aidol.prompts")
sys.modules["aidol"] = _aidol
sys.modules["aidol.prompts"] = _aidol_prompts
_common = _load_module("aidol.prompts.common", "prompts/common.py")
_aidol_prompts.common = _common

_aidol_prompts_cp = types.ModuleType("aidol.prompts.companion_profile")
sys.modules["aidol.prompts.companion_profile"] = _aidol_prompts_cp
_base = _load_module(
    "aidol.prompts.companion_profile.base",
    "prompts/companion_profile/base.py",
)
_aidol_prompts_cp.base = _base
profile = _load_module(
    "aidol.prompts.companion_profile.profile",
    "prompts/companion_profile/profile.py",
)
_aidol_prompts_cp.profile = profile

CompanionProfilePromptContext = profile.CompanionProfilePromptContext
build_companion_profile_prompt = profile.build_companion_profile_prompt

# ── 조합 로드 + 범위 필터 ──
# 우선순위: --combinations 명시 경로 > companion_profile_combinations_{block}.json
if args.combinations:
    COMBO_PATH = Path(args.combinations)
else:
    COMBO_PATH = Path(
        f"prompts/companion_profile/companion_profile_combinations_{BLOCK_NAME}.json"
    )
if not COMBO_PATH.exists():
    raise FileNotFoundError(f"조합 파일을 찾을 수 없음: {COMBO_PATH}")
print(f"Combinations: {COMBO_PATH}")
with open(COMBO_PATH, "r", encoding="utf-8") as f:
    combo_data = json.load(f)
ALL_COMBINATIONS = combo_data["combinations"]

if RANGE_START is None:
    RANGE_START, RANGE_END = 1, len(ALL_COMBINATIONS)

if RANGE_END > len(ALL_COMBINATIONS):
    raise ValueError(
        f"--range end {RANGE_END} 가 전체 조합 수 {len(ALL_COMBINATIONS)} 를 초과"
    )

COMBINATIONS = ALL_COMBINATIONS[RANGE_START - 1 : RANGE_END]
CHUNK_TAG = f"{RANGE_START:03d}-{RANGE_END:03d}"
EXP_LABEL = f"Companion Profile — {FOLDER_NAME} / {BLOCK_NAME} / C{CHUNK_TAG} @ {REGION}"
print(f"범위: {RANGE_START}~{RANGE_END}")
print(f"전체 {len(ALL_COMBINATIONS)}개 중 {len(COMBINATIONS)}개 실행 예정")

def combo_to_context(combo: dict) -> CompanionProfilePromptContext:
    """sample combo dict → CompanionProfilePromptContext."""
    return CompanionProfilePromptContext(
        gender_key=combo["gender_key"],
        ethnicity_key=combo["ethnicity_key"],
        mood_key=combo["mood_key"],
        eye_color_key=combo["eye_color_key"],
        face_shape_key=combo["face_shape_key"],
        hair_color_key=combo["hair_color_key"],
        hair_style_key=combo["hair_style_key"],
        skin_detail_key=combo["skin_detail_key"],
    )


def combo_label(combo: dict) -> str:
    """슬롯값을 join한 한 줄 라벨. 콘솔 로그/HTML 프롬프트 프리뷰용."""
    identity = combo.get("face_shape_key") or "-"
    hair = " ".join(filter(None, [combo.get("hair_color_key"), combo.get("hair_style_key")]))
    parts = [
        combo.get("gender_key"),
        combo.get("ethnicity_key"),
        combo.get("mood_key"),
        hair,
        identity,
    ]
    return " / ".join(p for p in parts if p)


# ── 이미지 생성 함수 ──
COST_PER_IMAGE = 0.045


MAX_ATTEMPTS = 14  # region 7개 × 2사이클
BACKOFF_SECS = 8   # 429 시 region 전환 전 대기


def _is_rate_limit(msg: str) -> bool:
    return "429" in msg or "Resource exhausted" in msg or "quota" in msg.lower()


def generate_image(prompt: str, filename: str) -> dict:
    start = time.time()
    result = {
        "filename": filename,
        "prompt": prompt,
        "elapsed": 0,
        "error": None,
        "image_path": None,
        "image_size": None,
        "cost": 0,
        "attempts": 0,
        "final_region": _current_region["name"],
    }

    parts: list = [Part.from_text(prompt)]

    region_idx = REGION_QUEUE.index(_current_region["name"]) if _current_region["name"] in REGION_QUEUE else 0
    last_err = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        result["attempts"] = attempt
        try:
            response = model.generate_content(
                parts,
                generation_config=GenerationConfig(
                    response_modalities=["IMAGE", "TEXT"],
                ),
            )

            saved = False
            for part in response.candidates[0].content.parts:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "mime_type", "").startswith("image/"):
                    img = Image.open(BytesIO(inline.data))
                    save_path = OUTPUT_DIR / filename
                    img.save(save_path)
                    result["image_path"] = str(save_path)
                    result["image_size"] = f"{img.width}x{img.height}"
                    result["cost"] = COST_PER_IMAGE
                    result["final_region"] = _current_region["name"]
                    saved = True
                    break

            if saved:
                result["error"] = None
                break

            last_err = "No image in response"
            print(f"  attempt {attempt}: {last_err} — 다음 region 시도")

        except Exception as e:
            last_err = str(e)
            rate_limited = _is_rate_limit(last_err)
            short = last_err.split("\n")[0][:120]
            print(f"  attempt {attempt}: {'429' if rate_limited else 'ERR'} {short}")
            if rate_limited:
                time.sleep(BACKOFF_SECS)

        region_idx = (region_idx + 1) % len(REGION_QUEUE)
        next_region = REGION_QUEUE[region_idx]
        switch_region(next_region)

    else:
        result["error"] = last_err or "unknown failure"

    result["elapsed"] = round(time.time() - start, 2)
    return result


# ── 실험 실행 ──
all_results = []

SLOT_KEYS = [
    "gender_key", "ethnicity_key", "mood_key", "eye_color_key",
    "face_shape_key",
    "hair_color_key", "hair_style_key",
    "skin_detail_key",
]

for idx, combo in enumerate(COMBINATIONS, start=RANGE_START):
    combo_id = combo["id"]
    ctx = combo_to_context(combo)
    prompt = build_companion_profile_prompt(ctx)

    filename = f"{combo_id}.png"

    print(f"\n[{idx}/{RANGE_END}] {combo_id}: {combo_label(combo)}")

    result = generate_image(prompt, filename)
    result["combo_id"] = combo_id
    result["combo_name"] = combo_label(combo)
    for _slot in SLOT_KEYS:
        result[_slot] = combo.get(_slot)
    all_results.append(result)

    status = "OK" if result["error"] is None else f"ERR: {result['error']}"
    print(f"  {status} ({result['elapsed']}s)")

    time.sleep(5)

all_df = pd.DataFrame(all_results)

print(f"\n{'=' * 60}")
print(f"총 {len(all_df)}건 생성")
print(f"성공: {len(all_df[all_df['error'].isna()])}건")
print(f"실패: {len(all_df[all_df['error'].notna()])}건")
print(f"총 비용: ${all_df['cost'].sum():.3f}")


# ── HTML 리포트 ──
def img_to_base64(path: str | None, max_width: int = 400) -> str:
    if not path or not Path(path).exists():
        return ""
    img = Image.open(path)
    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, int(img.height * ratio)))
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


def generate_report(df, combinations, filename):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    total_ok = len(df[df["error"].isna()])
    total_err = len(df[df["error"].notna()])
    total_cost = df["cost"].sum()
    avg_time = df["elapsed"].mean() if len(df) else 0

    first_prompt = build_companion_profile_prompt(combo_to_context(combinations[0]))
    _first_label = combo_label(combinations[0])
    first_label = f'{combinations[0]["id"]}: {_first_label}' if _first_label else combinations[0]["id"]

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>{EXP_LABEL}</title>
<style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{ font-family: 'Pretendard', sans-serif; background: #faf9f6; color: #333; padding: 24px; }}
    h1 {{ font-size: 24px; margin-bottom: 8px; }}
    .meta {{ color: #888; font-size: 13px; margin-bottom: 24px; }}
    .stats {{ display: flex; gap: 16px; margin-bottom: 32px; flex-wrap: wrap; }}
    .stat-card {{ background: #fff; border: 1px solid #e0e0e0; border-radius: 8px; padding: 16px 20px; }}
    .stat-card .label {{ font-size: 12px; color: #888; }}
    .stat-card .value {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    .prompt-section {{ background: #fff; border: 1px solid #e0e0e0; border-radius: 8px; padding: 20px 24px; margin-bottom: 32px; }}
    .prompt-section h2 {{ font-size: 16px; font-weight: 700; margin-bottom: 4px; }}
    .prompt-section .prompt-label {{ font-size: 13px; color: #888; margin-bottom: 12px; }}
    .prompt-section pre {{ font-size: 12px; line-height: 1.6; white-space: pre-wrap; word-break: break-word; background: #f5f5f0; padding: 16px; border-radius: 6px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 16px; }}
    .card {{ background: #fff; border: 1px solid #e0e0e0; border-radius: 8px; overflow: hidden; }}
    .card .main-img {{ width: 100%; display: block; }}
    .card .info {{ padding: 12px; }}
    .card .combo-id {{ font-weight: 700; font-size: 13px; color: #555; }}
    .card .tags {{ margin-top: 8px; display: flex; flex-wrap: wrap; gap: 4px; }}
    .tag {{ font-size: 10px; padding: 2px 6px; background: #eee; border-radius: 4px; color: #444; }}
    .tag.mood {{ background: #e8f0ff; }}
    .tag.eye {{ background: #e8fff4; }}
    .tag.hair {{ background: #fff4e8; }}
    .tag.skin {{ background: #fff0f0; }}
    .tag.impression {{ background: #f4e8ff; }}
    .error {{ background: #fff0f0; color: #c00; padding: 12px; font-size: 11px; }}
</style>
</head>
<body>
<h1>{EXP_LABEL}</h1>
<div class="meta">생성일: {now} | 폴더: {FOLDER_NAME} | 범위: C{CHUNK_TAG} | region: {REGION}</div>
<div class="stats">
    <div class="stat-card"><div class="label">성공</div><div class="value">{total_ok}</div></div>
    <div class="stat-card"><div class="label">실패</div><div class="value">{total_err}</div></div>
    <div class="stat-card"><div class="label">총 비용</div><div class="value">${total_cost:.3f}</div></div>
    <div class="stat-card"><div class="label">평균 시간</div><div class="value">{avg_time:.1f}s</div></div>
</div>
<div class="prompt-section">
    <h2>Prompt Preview</h2>
    <div class="prompt-label">{first_label}</div>
    <pre>{first_prompt}</pre>
</div>
<div class="grid">
"""

    _slot_order = [
        ("gender_key", ""),
        ("ethnicity_key", ""),
        ("mood_key", "mood"),
        ("eye_color_key", "eye"),
        ("face_shape_key", "impression"),
        ("hair_color_key", "hair"),
        ("hair_style_key", "hair"),
        ("skin_detail_key", "skin"),
    ]

    for _, row in df.iterrows():
        if row["error"] is not None and pd.notna(row["error"]):
            html += '<div class="card">'
            html += f'<div class="error">ERR: {row["error"]}</div>'
            html += '<div class="info">'
            html += f'<div class="combo-id">{row["combo_id"]}</div>'
            html += "</div></div>"
            continue

        b64 = img_to_base64(row["image_path"])
        html += '<div class="card">'
        if b64:
            html += f'<img class="main-img" src="{b64}">'
        html += '<div class="info">'
        html += f'<div class="combo-id">{row["combo_id"]}</div>'
        html += '<div class="tags">'
        for _slot, _cls in _slot_order:
            _v = row.get(_slot)
            if pd.notna(_v) and _v:
                _extra = f" {_cls}" if _cls else ""
                html += f'<span class="tag{_extra}">{_v}</span>'
        html += "</div>"
        html += "</div></div>"

    html += "</div></body></html>"

    report_path = Path(filename)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html, encoding="utf-8")
    return str(report_path)


report_filename = OUTPUT_DIR / f"{FOLDER_NAME}-C{CHUNK_TAG}-report.html"
report_path = generate_report(all_df, COMBINATIONS, filename=str(report_filename))
print(f"HTML 리포트 저장: {report_path}")
print("\n실험 완료!")
