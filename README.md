# 영어 단어 퀴즈 프로그램

사진에 있는 영어 단어/한글 뜻을 OCR로 읽어와 단어장을 만들고, 순서 또는 랜덤 퀴즈로 학습하는 앱입니다.

## 기능

- 이미지 업로드 (복수 파일 가능)
- OCR로 단어/뜻 자동 추출
- 추출 결과 표에서 직접 수정/추가
- 순서대로/랜덤 퀴즈
- 영어 -> 한글 또는 한글 -> 영어 방향 선택

## 설치

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 중요: Tesseract OCR 설치

`pytesseract`는 시스템에 Tesseract가 설치되어 있어야 동작합니다.

macOS(Homebrew):

```bash
brew install tesseract tesseract-lang
```

설치 후 앱 실행:

```bash
streamlit run app.py
```

## OCR 인식 팁

- 이미지 해상도가 높을수록 정확도가 올라갑니다.
- 한 줄에 `영어 - 한글뜻` 형태일수록 잘 파싱됩니다.
- OCR 결과가 완벽하지 않을 수 있으니, 앱의 표에서 단어를 직접 수정하세요.
