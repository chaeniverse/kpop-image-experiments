# kpop-image-experiments

K-Pop 가상 아이돌 앱의 **연습생 캐스팅 이미지** 와 **콘텐츠 컷 이미지** 를 prompt 격자 + 반복 생성으로 정제한 실험 runner 모음.

## 코드 구성

| 파일 | 용도 | 관련 포스트 |
|---|---|---|
| `code/companion-profile/run_casting_experiment.py` | 연습생 (companion profile) 이미지 격자 조합 실험. Vertex AI 인증, region/range/run argparse 로 터미널별 병렬 실행 지원, 조합당 1장 생성 + PNG/HTML report 저장. | [Casting Image Generation](https://chaeniverse.github.io/projects/kpop-virtual-idol-casting-image/) |
| `code/photocard/run_daily_experiment.py` | 일상(daily) scene 콘텐츠 이미지 생성. 캐스팅 이미지 reference + 조합 grid + trial 반복으로 친근한 일상 컷 평가. | [Content Image Generation](https://chaeniverse.github.io/projects/kpop-virtual-idol-content-generation/) |
| `code/photocard/run_finger_experiment.py` | 시그니처 포즈(finger heart) scene 콘텐츠 이미지 생성. 정형 포즈의 일관성 검증을 위한 변종 실험. | [Content Image Generation](https://chaeniverse.github.io/projects/kpop-virtual-idol-content-generation/) |
| `code/photocard/run_school_experiment.py` | 특정 장소 배경(school) scene 콘텐츠 이미지 생성. 장소 narrative 의 prompt 표현력 검증. | [Content Image Generation](https://chaeniverse.github.io/projects/kpop-virtual-idol-content-generation/) |

## 실행 메모

본 repo는 **참조용 구현**입니다. runner는 다음 외부 의존성을 갖고 있어 직접 clone 후 바로 실행되지는 않습니다:

- `prompts/companion_profile/` — 연습생 prompt 모듈 + combinations JSON (비공개)
- `prompts/photocard/{daily,finger,school}_prompt.py` + 조합 JSON (비공개)
- `experiments/casting/reference/*.png` — 캐스팅 reference 이미지 (비공개)
- 환경: `google-genai`, `pillow`, `pandas`, Vertex AI 인증 (`GOOGLE_CLOUD_PROJECT`) 또는 Gemini API key (`GEMINI_API_KEY`)

환경변수:

```bash
export GEMINI_API_KEY=<your-gemini-api-key>
export GOOGLE_CLOUD_PROJECT=<your-gcp-project>
export IMAGE_MODEL=<image-generation-model>
export AIDOL_AI_ROOT=<your-project-root-with-prompts/-and-experiments/-dirs>
```

## 보안

K-Pop 가상 아이돌 앱 내부 정보 (실제 prompt 본문, 캐릭터 ID, 레퍼런스 이미지, GCP project, API key, 특정 모델 식별자) 는 본 repo에 포함되지 않습니다. 모든 민감 값은 환경변수와 외부 모듈 경로로만 참조됩니다.
