"""
Finger Heart 콘텐츠 이미지 프롬프트 실험 스크립트
- run_daily_experiment.py 기반
- finger_prompt.py + daily_combinations.json (인덱스 modulo 매핑)
- 캐스팅 이미지 6장 × 조합 6개 × 시행 1회 = 36장
"""

import os
import json
import time
import base64
import importlib.util
from pathlib import Path
from datetime import datetime
from io import BytesIO

import pandas as pd
from PIL import Image
from google import genai
from google.genai import types

# ── 프로젝트 루트로 이동 ──
os.chdir(os.environ.get("AIDOL_AI_ROOT", "."))

# ── 실험 설정 ──
CONTENT_TYPE = "finger"
TRIAL_TAG = "finger-heart-v5-6chars"
STAMP = datetime.now().strftime("%m%d-%H%M")

EXP_ID = f"{CONTENT_TYPE}-{TRIAL_TAG}-{STAMP}"
EXP_LABEL = f"Finger Heart — {TRIAL_TAG}"

print(f"실험 ID: {EXP_ID}")

# ── API & 경로 설정 ──
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL_ID = os.environ.get("IMAGE_MODEL", "<image-generation-model>")

# 캐스팅 이미지 폴더 (무작위 1장 선택)
CASTING_IMG_DIR = Path("experiments/casting/reference")

SELECTED_FILES = [
    "casting-reference_G4_t1.png",
    "casting-reference_MIX3_t1.png",
    "casting-reference_MIX4_t1.png",
    "casting-reference_G3_t1.png",
    "casting-reference_A2_t1.png",
    "casting-reference_G2_t1.png",
]
CASTING_IMAGES = [CASTING_IMG_DIR / f for f in SELECTED_FILES]

# 출력 폴더
OUTPUT_DIR = Path(f"experiments/contents/{EXP_ID}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Model: {MODEL_ID}")
print(f"Casting images: {[p.name for p in CASTING_IMAGES]}")
print(f"Output: {OUTPUT_DIR}")

# ── 1. 프롬프트 & 조합 데이터 로드 ──
import sys
sys.path.insert(0, os.path.abspath("prompts"))
from contents import finger_prompt as finger_mod

print(f"finger_prompt 옵션 수: scene={len(finger_mod.SCENE_OPTIONS)}, gaze={len(finger_mod.GAZE_OPTIONS)}, "
      f"expression={len(finger_mod.EXPRESSION_OPTIONS)}, outfit={len(finger_mod.OUTFIT_OPTIONS)}, "
      f"camera={len(finger_mod.CAMERA_OPTIONS)}, atmosphere={len(finger_mod.ATMOSPHERE_OPTIONS)}")


def build_prompt_mapped(combo: dict) -> str:
    """finger_combinations.json 키를 그대로 finger_prompt에 전달."""
    mapped = {
        "scene": combo["scene"],
        "gaze": combo["gaze"],
        "expression": combo["expression"],
        "outfit": combo["outfit"],
        "camera": combo["camera"],
        "atmosphere": combo["atmosphere"],
    }
    return finger_mod.build_prompt(mapped)


with open("prompts/contents/finger_combinations.json", "r", encoding="utf-8") as f:
    combo_data = json.load(f)
COMBINATIONS = combo_data["combinations"]

print(f"총 {len(COMBINATIONS)}개 조합 로드됨")
print(f"캐스팅 이미지 {len(CASTING_IMAGES)}장 선택됨")
print(f"예상 생성 수: {len(CASTING_IMAGES)} × {len(COMBINATIONS)} × 1 = "
      f"{len(CASTING_IMAGES) * len(COMBINATIONS)}장")

# ── 2. 이미지 생성 함수 ──
COST_PER_IMAGE_05K = 0.045


def load_reference_image(img_path: Path) -> Image.Image:
    return Image.open(img_path)


def generate_image(prompt: str, reference_img: Image.Image, filename: str) -> dict:
    start = time.time()
    result = {
        "filename": filename,
        "prompt": prompt,
        "elapsed": 0,
        "error": None,
        "image_path": None,
        "image_size": None,
        "cost": 0,
    }

    try:
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=[reference_img, prompt],
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
            ),
        )

        for part in response.candidates[0].content.parts:
            if part.inline_data is not None:
                img_data = part.inline_data.data
                img = Image.open(BytesIO(img_data))
                save_path = OUTPUT_DIR / filename
                img.save(save_path)
                result["image_path"] = str(save_path)
                result["image_size"] = f"{img.width}x{img.height}"
                result["cost"] = COST_PER_IMAGE_05K
                break

        if result["image_path"] is None:
            result["error"] = "No image in response"

    except Exception as e:
        result["error"] = str(e)

    result["elapsed"] = round(time.time() - start, 2)
    return result


# ── 3. 실험 실행 ──
TRIALS_PER_COMBO = 1
all_results = []

for img_path in CASTING_IMAGES:
    char_id = img_path.stem
    ref_img = load_reference_image(img_path)

    print(f"\n{'#'*60}")
    print(f"캐릭터: {char_id}")
    print(f"{'#'*60}")

    for combo in COMBINATIONS:
        combo_id = combo["id"]
        prompt = build_prompt_mapped(combo)

        print(f"\n  조합 {combo_id}: {combo['label']}")

        for trial in range(1, TRIALS_PER_COMBO + 1):
            filename = f"{EXP_ID}_{char_id}_{combo_id}_t{trial}.png"
            result = generate_image(prompt, ref_img, filename)
            result["char_id"] = char_id
            result["combo_id"] = combo_id
            result["combo_label"] = combo["label"]
            result["trial"] = trial
            all_results.append(result)

            status = "OK" if result["error"] is None else f"ERR: {result['error']}"
            print(f"    t{trial}: {status} ({result['elapsed']}s)")

            time.sleep(5)

# ── 3.2 결과 DataFrame 저장 ──
all_df = pd.DataFrame(all_results)
csv_path = OUTPUT_DIR / f"{EXP_ID}-results.csv"
all_df.to_csv(csv_path, index=False)

print(f"\n{'='*60}")
print(f"총 {len(all_df)}건 생성")
print(f"성공: {len(all_df[all_df['error'].isna()])}건")
print(f"실패: {len(all_df[all_df['error'].notna()])}건")
print(f"총 비용: ${all_df['cost'].sum():.3f}")
print(f"CSV 저장: {csv_path}")


# ── 4. HTML 리포트 생성 ──
def img_to_base64(path: str, max_width: int = 400) -> str:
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


def generate_report(df, combinations, casting_images, filename):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    total_ok = len(df[df["error"].isna()])
    total_err = len(df[df["error"].notna()])
    total_cost = df["cost"].sum()
    avg_time = df["elapsed"].mean()

    first_prompt = build_prompt_mapped(combinations[0])
    first_label = f'{combinations[0]["id"]}: {combinations[0]["label"]}'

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
    .stats {{ display: flex; gap: 16px; margin-bottom: 32px; }}
    .stat-card {{ background: #fff; border: 1px solid #e0e0e0; border-radius: 8px; padding: 16px 20px; }}
    .stat-card .label {{ font-size: 12px; color: #888; }}
    .stat-card .value {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    .prompt-section {{ background: #fff; border: 1px solid #e0e0e0; border-radius: 8px; padding: 20px 24px; margin-bottom: 32px; }}
    .prompt-section h2 {{ font-size: 16px; font-weight: 700; margin-bottom: 4px; }}
    .prompt-section .prompt-label {{ font-size: 13px; color: #888; margin-bottom: 12px; }}
    .prompt-section pre {{ font-size: 12px; line-height: 1.6; white-space: pre-wrap; word-break: break-word; background: #f5f5f0; padding: 16px; border-radius: 6px; }}
    .char-section {{ margin-bottom: 48px; }}
    .char-title {{ font-size: 18px; font-weight: 700; margin-bottom: 16px; padding-bottom: 8px; border-bottom: 2px solid #333; }}
    .ref-img {{ width: 120px; border-radius: 8px; margin-bottom: 16px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 16px; }}
    .card {{ background: #fff; border: 1px solid #e0e0e0; border-radius: 8px; overflow: hidden; }}
    .card img {{ width: 100%; display: block; }}
    .card .info {{ padding: 12px; }}
    .card .combo-label {{ font-weight: 600; font-size: 14px; margin-bottom: 4px; }}
    .card .combo-detail {{ font-size: 11px; color: #888; }}
    .error {{ background: #fff0f0; color: #c00; padding: 12px; font-size: 12px; }}
</style>
</head>
<body>
<h1>{EXP_LABEL}</h1>
<div class="meta">생성일: {now} | 실험 ID: {EXP_ID}</div>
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
"""

    for img_path in casting_images:
        char_id = img_path.stem
        char_df = df[df["char_id"] == char_id]
        ref_b64 = img_to_base64(str(img_path), max_width=120)

        html += f'<div class="char-section">'
        html += f'<div class="char-title">{char_id}</div>'
        if ref_b64:
            html += f'<img class="ref-img" src="{ref_b64}" alt="reference">'
        html += '<div class="grid">'

        for _, row in char_df.iterrows():
            if row["error"] is not None and pd.notna(row["error"]):
                html += f'<div class="card"><div class="error">ERR: {row["error"]}</div>'
                html += f'<div class="info"><div class="combo-label">{row["combo_label"]}</div></div></div>'
            else:
                b64 = img_to_base64(row["image_path"])
                html += f'<div class="card">'
                if b64:
                    html += f'<img src="{b64}">'
                html += f'<div class="info">'
                html += f'<div class="combo-label">{row["combo_label"]}</div>'
                html += f'<div class="combo-detail">{row["combo_id"]} | {row["image_size"]} | {row["elapsed"]}s</div>'
                html += '</div></div>'

        html += '</div></div>'

    html += '</body></html>'

    report_path = Path(filename)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html, encoding="utf-8")
    return str(report_path)


report_path = generate_report(
    all_df,
    COMBINATIONS,
    CASTING_IMAGES,
    filename=str(OUTPUT_DIR / f"{EXP_ID}-report.html"),
)
print(f"HTML 리포트 저장: {report_path}")
print("\n실험 완료!")
