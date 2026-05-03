import random
import re
from dataclasses import dataclass
from typing import List, Optional

import pytesseract
import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

QUIZ_ROUND_SIZE = 30


@dataclass
class VocabItem:
    english: str
    korean: str


def has_hangul(text: str) -> bool:
    return bool(re.search(r"[가-힣]", text))


def is_english_token(text: str) -> bool:
    candidate = text.strip()
    if has_hangul(candidate):
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9' -]*", candidate))


def clean_line(line: str) -> str:
    line = line.strip()
    line = re.sub(r"\s+", " ", line)
    return line


def normalize_english(text: str) -> str:
    text = clean_line(text)
    text = re.sub(r"[가-힣]+", " ", text)
    text = re.sub(r"[^A-Za-z0-9' -]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_korean(text: str) -> str:
    text = clean_line(text)
    # Korean meaning field should never keep latin words.
    text = re.sub(r"[A-Za-z][A-Za-z0-9' -]*", " ", text)
    text = re.sub(r"[^가-힣0-9\s,./()~]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # OCR can split one Korean word into single-syllable chunks: "단 속 하 다" -> "단속하다"
    tokens = text.split(" ")
    if len(tokens) >= 2 and all(re.fullmatch(r"[가-힣]", token) for token in tokens):
        return "".join(tokens)
    return text


def sanitize_vocab_items(raw_items: List[dict]) -> List[dict]:
    sanitized: List[dict] = []
    seen = set()
    for row in raw_items:
        english = normalize_english(str(row.get("english", "")))
        korean = normalize_korean(str(row.get("korean", "")))
        if not is_english_token(english) or not has_hangul(korean):
            continue
        pair = (english.lower(), korean)
        if pair not in seen:
            seen.add(pair)
            sanitized.append({"english": english, "korean": korean})
    return sanitized


def split_line_to_pair(line: str) -> Optional[VocabItem]:
    normalized = clean_line(line)
    if not normalized:
        return None

    # 1) explicit separators
    # Keep plain hyphen inside words: "mind-boggling" should stay as one English token.
    parts = re.split(r"\s*(?::|\||->|=)\s*|\s+(?:-|–|—)\s+", normalized, maxsplit=1)
    if len(parts) == 2:
        english = normalize_english(parts[0])
        korean = normalize_korean(parts[1])
        if is_english_token(english) and has_hangul(korean):
            return VocabItem(english=english, korean=korean)

    # 2) fallback: english head + korean tail
    fallback = re.match(r"^([A-Za-z][A-Za-z0-9' -]{0,50})\s+(.+)$", normalized)
    if fallback:
        english = normalize_english(fallback.group(1))
        korean = normalize_korean(fallback.group(2))
        if is_english_token(english) and has_hangul(korean):
            return VocabItem(english=english, korean=korean)

    # 3) fallback: split by first Hangul position for noisy OCR lines
    first_hangul = re.search(r"[가-힣]", normalized)
    if first_hangul:
        cut = first_hangul.start()
        english = normalize_english(normalized[:cut])
        korean = normalize_korean(normalized[cut:])
        if is_english_token(english) and has_hangul(korean):
            return VocabItem(english=english, korean=korean)

    return None


def split_line_to_pairs(line: str) -> List[VocabItem]:
    normalized = clean_line(line)
    if not normalized:
        return []

    pairs: List[VocabItem] = []
    seen = set()

    # Handle merged OCR lines like:
    # "unbiased: 편견 없는 tranquil: 평온한"
    multi_pattern = re.compile(
        r"([A-Za-z][A-Za-z0-9' -]{0,50})\s*(?::|\||->|=|\s+(?:-|–|—)\s+)\s*(.+?)(?=\s+[A-Za-z][A-Za-z0-9' -]{0,50}\s*(?::|\||->|=|\s+(?:-|–|—)\s+)|$)"
    )
    for eng_raw, kor_raw in multi_pattern.findall(normalized):
        english = normalize_english(eng_raw)
        korean = normalize_korean(kor_raw)
        if is_english_token(english) and has_hangul(korean):
            key = (english.lower(), korean)
            if key not in seen:
                seen.add(key)
                pairs.append(VocabItem(english=english, korean=korean))

    if pairs:
        return pairs

    single = split_line_to_pair(normalized)
    return [single] if single else []


def parse_vocab_lines(raw_text: str) -> List[VocabItem]:
    items: List[VocabItem] = []
    seen = set()

    for raw_line in raw_text.splitlines():
        line_items = split_line_to_pairs(raw_line)
        for item in line_items:
            pair = (item.english.lower(), item.korean)
            if pair not in seen:
                seen.add(pair)
                items.append(item)

    return items


def ocr_images(images: List[Image.Image]) -> str:
    def preprocess_image(image: Image.Image) -> Image.Image:
        gray = ImageOps.grayscale(image)
        upscaled = gray.resize((gray.width * 2, gray.height * 2), Image.Resampling.LANCZOS)
        contrast = ImageEnhance.Contrast(upscaled).enhance(1.7)
        sharp = contrast.filter(ImageFilter.SHARPEN)
        bw = sharp.point(lambda p: 255 if p > 165 else 0)
        return bw

    text_blocks = []
    for image in images:
        # lang "eng+kor" is best for mixed English/Korean vocabulary sheets.
        processed = preprocess_image(image)
        text = pytesseract.image_to_string(
            processed,
            lang="eng+kor",
            config="--oem 3 --psm 6 -c preserve_interword_spaces=1",
        )
        text_blocks.append(text)
    return "\n".join(text_blocks)


def merge_vocab_items(base_items: List[dict], new_items: List[VocabItem]) -> List[dict]:
    merged = sanitize_vocab_items(base_items)
    seen = {(item["english"].lower(), item["korean"]) for item in merged}
    for item in new_items:
        english = normalize_english(item.english)
        korean = normalize_korean(item.korean)
        if not is_english_token(english) or not has_hangul(korean):
            continue
        pair = (english.lower(), korean)
        if pair not in seen:
            seen.add(pair)
            merged.append({"english": english, "korean": korean})

    return merged


def build_choices(valid_items: List[dict], correct_korean: str, choice_count: int = 4) -> List[str]:
    unique_korean = []
    seen = set()
    for item in valid_items:
        korean = normalize_korean(str(item.get("korean", "")))
        if korean and korean not in seen:
            seen.add(korean)
            unique_korean.append(korean)

    wrong_pool = [k for k in unique_korean if k != correct_korean]
    random.shuffle(wrong_pool)
    selected = [correct_korean] + wrong_pool[: max(0, choice_count - 1)]
    random.shuffle(selected)
    return selected


def prepare_current_question(valid_items: List[dict]):
    idx = st.session_state.quiz_order[st.session_state.quiz_index]
    current = valid_items[idx]
    english = normalize_english(str(current["english"]))
    korean = normalize_korean(str(current["korean"]))

    st.session_state.current_english = english
    st.session_state.current_korean = korean
    st.session_state.current_choices = build_choices(valid_items, korean, choice_count=4)
    st.session_state.quiz_answered = False
    st.session_state.quiz_selected = ""
    st.session_state.quiz_correct = False


def reset_quiz():
    st.session_state.quiz_index = 0
    st.session_state.quiz_order = []
    st.session_state.quiz_started = False
    st.session_state.current_english = ""
    st.session_state.current_korean = ""
    st.session_state.current_choices = []
    st.session_state.quiz_answered = False
    st.session_state.quiz_selected = ""
    st.session_state.quiz_correct = False
    st.session_state.quiz_score = 0
    st.session_state.quiz_total_questions = 0
    st.session_state.quiz_wrong_indices = []
    st.session_state.quiz_finished = False


st.set_page_config(page_title="영단어 퀴즈 메이커", layout="wide")
st.title("영단어 퀴즈 메이커")
st.caption("사진에서 단어를 읽어와 순차/랜덤 퀴즈로 학습합니다.")
st.markdown(
    """
    <style>
    .next-quiz-btn button {
        min-height: 58px;
        border-radius: 999px;
        font-size: 1.05rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "vocab_items" not in st.session_state:
    st.session_state.vocab_items = []
if "quiz_started" not in st.session_state:
    st.session_state.quiz_started = False
if "quiz_order" not in st.session_state:
    st.session_state.quiz_order = []
if "quiz_index" not in st.session_state:
    st.session_state.quiz_index = 0
if "current_english" not in st.session_state:
    st.session_state.current_english = ""
if "current_korean" not in st.session_state:
    st.session_state.current_korean = ""
if "current_choices" not in st.session_state:
    st.session_state.current_choices = []
if "quiz_answered" not in st.session_state:
    st.session_state.quiz_answered = False
if "quiz_selected" not in st.session_state:
    st.session_state.quiz_selected = ""
if "quiz_correct" not in st.session_state:
    st.session_state.quiz_correct = False
if "quiz_score" not in st.session_state:
    st.session_state.quiz_score = 0
if "quiz_total_questions" not in st.session_state:
    st.session_state.quiz_total_questions = 0
if "quiz_wrong_indices" not in st.session_state:
    st.session_state.quiz_wrong_indices = []
if "quiz_finished" not in st.session_state:
    st.session_state.quiz_finished = False

with st.sidebar:
    st.header("1) 단어 이미지 업로드")
    uploaded_files = st.file_uploader(
        "영어 단어와 뜻풀이가 적힌 이미지를 올리세요",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )

    if st.button("OCR 실행", use_container_width=True):
        if not uploaded_files:
            st.warning("먼저 이미지를 업로드해주세요.")
        else:
            images = [Image.open(f) for f in uploaded_files]
            with st.spinner("이미지를 분석 중입니다..."):
                raw_text = ocr_images(images)
                items = parse_vocab_lines(raw_text)

            st.session_state.vocab_items = merge_vocab_items(st.session_state.vocab_items, items)
            reset_quiz()

            if items:
                st.success(f"{len(items)}개의 단어를 추출했습니다.")
            else:
                st.error("단어를 찾지 못했습니다. 이미지 품질/형식을 확인해주세요.")

st.subheader("2) 직접 입력으로 단어 추가")
col_manual_single, col_manual_bulk = st.columns(2)

with col_manual_single:
    st.markdown("#### 단어 1개 추가")
    with st.form("manual_single_form", clear_on_submit=True):
        manual_english = st.text_input("영어 단어")
        manual_korean = st.text_input("한글 뜻")
        add_single = st.form_submit_button("추가")
        if add_single:
            english = normalize_english(manual_english)
            korean = normalize_korean(manual_korean)
            if not english or not korean:
                st.warning("영어 단어와 한글 뜻을 모두 입력해주세요.")
            elif not is_english_token(english):
                st.warning("영어 단어 형식이 올바르지 않습니다.")
            elif not has_hangul(korean):
                st.warning("한글 뜻에 한글이 포함되어야 합니다.")
            else:
                st.session_state.vocab_items = merge_vocab_items(
                    st.session_state.vocab_items, [VocabItem(english=english, korean=korean)]
                )
                reset_quiz()
                st.success("단어를 추가했습니다.")

with col_manual_bulk:
    st.markdown("#### 여러 줄 일괄 추가")
    with st.form("manual_bulk_form"):
        bulk_text = st.text_area(
            "한 줄에 하나씩 입력 (예: apple - 사과)",
            height=150,
            placeholder="apple - 사과\nbook : 책\nrun 달리다",
        )
        add_bulk = st.form_submit_button("일괄 추가")
        if add_bulk:
            parsed_items = parse_vocab_lines(bulk_text)
            if not parsed_items:
                st.warning("추가할 단어를 찾지 못했습니다. 입력 형식을 확인해주세요.")
            else:
                before_count = len(st.session_state.vocab_items)
                st.session_state.vocab_items = merge_vocab_items(st.session_state.vocab_items, parsed_items)
                reset_quiz()
                added_count = len(st.session_state.vocab_items) - before_count
                st.success(f"{added_count}개 단어를 추가했습니다.")

st.subheader("3) 단어 목록 확인/수정")

if st.session_state.vocab_items:
    edited = st.data_editor(
        st.session_state.vocab_items,
        num_rows="dynamic",
        use_container_width=True,
        key="vocab_editor",
    )
    st.session_state.vocab_items = sanitize_vocab_items(edited)
else:
    st.info("이미지를 업로드하고 OCR을 실행하면 단어 목록이 표시됩니다.")

st.divider()
st.subheader("4) 퀴즈")

mode = st.radio("출제 순서", options=["순서대로", "랜덤"], horizontal=True)

valid_items = [
    item
    for item in st.session_state.vocab_items
    if str(item.get("english", "")).strip() and str(item.get("korean", "")).strip()
]

col_start, col_reset = st.columns([1, 1])

with col_start:
    if st.button("퀴즈 시작 / 재시작", use_container_width=True):
        if not valid_items:
            st.warning("퀴즈를 시작할 단어가 없습니다.")
        else:
            total = min(QUIZ_ROUND_SIZE, len(valid_items))
            order = list(range(len(valid_items)))
            if mode == "랜덤":
                random.shuffle(order)
                order = order[:total]
            else:
                order = order[:total]

            st.session_state.quiz_order = order
            st.session_state.quiz_total_questions = len(order)
            st.session_state.quiz_index = 0
            st.session_state.quiz_started = True
            st.session_state.quiz_score = 0
            st.session_state.quiz_wrong_indices = []
            st.session_state.quiz_finished = False
            prepare_current_question(valid_items)

with col_reset:
    if st.button("퀴즈 종료", use_container_width=True):
        reset_quiz()

if st.session_state.quiz_started and st.session_state.quiz_order:
    english = st.session_state.current_english
    korean = st.session_state.current_korean
    total_questions = st.session_state.quiz_total_questions or len(st.session_state.quiz_order)
    current_no = st.session_state.quiz_index + 1

    st.markdown(f"### 문제 {current_no} / {total_questions}")
    st.progress(min(current_no / max(total_questions, 1), 1.0))
    st.write(f"**현재 점수:** {st.session_state.quiz_score} / {total_questions}")
    st.write(f"**영어 단어:** {english}")
    st.caption("아래 보기에서 알맞은 뜻을 선택하세요.")

    for i, choice in enumerate(st.session_state.current_choices):
        if st.button(choice, key=f"choice_{st.session_state.quiz_index}_{i}", use_container_width=True):
            if not st.session_state.quiz_answered:
                st.session_state.quiz_answered = True
                st.session_state.quiz_selected = choice
                st.session_state.quiz_correct = choice == korean
                if st.session_state.quiz_correct:
                    st.session_state.quiz_score += 1
                else:
                    wrong_idx = st.session_state.quiz_order[st.session_state.quiz_index]
                    if wrong_idx not in st.session_state.quiz_wrong_indices:
                        st.session_state.quiz_wrong_indices.append(wrong_idx)

    if st.session_state.quiz_answered:
        if st.session_state.quiz_correct:
            st.success("정답입니다!")
        else:
            st.error(f"오답입니다. 정답: {korean}")
        st.caption(f"선택한 답: {st.session_state.quiz_selected}")

    st.markdown('<div class="next-quiz-btn">', unsafe_allow_html=True)
    next_clicked = st.button("계속하기", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    if next_clicked:
        if not st.session_state.quiz_answered:
            st.warning("먼저 보기를 선택해주세요.")
        elif st.session_state.quiz_index + 1 < total_questions:
            st.session_state.quiz_index += 1
            prepare_current_question(valid_items)
            st.rerun()
        else:
            st.success(
                f"게임 라운드 완료! 최종 점수: {st.session_state.quiz_score} / {total_questions}"
            )
            st.session_state.quiz_started = False
            st.session_state.quiz_finished = True
else:
    st.caption(f"퀴즈를 시작하면 게임 라운드(최대 {QUIZ_ROUND_SIZE}문제)가 시작됩니다.")

if st.session_state.quiz_finished:
    wrong_count = len(st.session_state.quiz_wrong_indices)
    if wrong_count > 0:
        st.info(f"이번 라운드 오답 {wrong_count}개가 저장되었습니다.")
        if st.button("오답만 다시 풀기", use_container_width=True):
            order = [idx for idx in st.session_state.quiz_wrong_indices if idx < len(valid_items)]
            if not order:
                st.warning("오답 목록을 찾지 못했습니다. 일반 퀴즈를 다시 시작해주세요.")
                st.session_state.quiz_finished = False
                st.rerun()
            if mode == "랜덤":
                random.shuffle(order)
            st.session_state.quiz_order = order
            st.session_state.quiz_total_questions = len(order)
            st.session_state.quiz_index = 0
            st.session_state.quiz_started = True
            st.session_state.quiz_finished = False
            st.session_state.quiz_score = 0
            st.session_state.quiz_wrong_indices = []
            prepare_current_question(valid_items)
            st.rerun()
    else:
        st.success("오답이 없습니다. 완벽해요!")
