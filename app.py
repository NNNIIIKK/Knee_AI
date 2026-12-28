
import streamlit as st
import torch
import sqlite3
from PIL import Image
from torchvision import transforms
from pathlib import Path
from datetime import datetime

# =========================
# НАСТРОЙКИ
# =========================

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "knee_model_new.pt"
DB_PATH = BASE_DIR / "history.db"

CLASSES = ["Normal", "Osteoporosis"]

st.set_page_config(
    page_title="Knee AI",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# СТИЛЬ ИНТЕРФЕЙСА
# =========================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #F5F8FC;
        color: #172B45;
    }

    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E4EAF2;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 2rem;
    }

    .brand {
        font-size: 25px;
        font-weight: 700;
        letter-spacing: 1px;
        color: #174A7E;
        margin-bottom: 4px;
    }

    .brand-subtitle {
        font-size: 12px;
        color: #8292A7;
        margin-bottom: 25px;
    }

    .page-title {
        font-size: 30px;
        font-weight: 700;
        color: #183B60;
        margin-bottom: 5px;
    }

    .page-subtitle {
        font-size: 14px;
        color: #77889D;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 17px;
        font-weight: 600;
        color: #24496F;
        margin-bottom: 12px;
    }

    .panel {
        background: #FFFFFF;
        border: 1px solid #E3EAF2;
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 16px;
    }

    .result-label {
        font-size: 13px;
        color: #8493A5;
        margin-bottom: 7px;
    }

    .result-value {
        font-size: 27px;
        font-weight: 700;
        color: #245F96;
    }

    .metric-label {
        color: #53677F;
        font-size: 13px;
        font-weight: 500;
    }

    .metric-value {
        color: #203D5B;
        font-size: 14px;
        font-weight: 600;
    }

    .stButton > button {
        background: #245F96;
        color: white;
        border: none;
        border-radius: 8px;
        min-height: 44px;
        font-weight: 600;
        transition: 0.2s;
    }

    .stButton > button:hover {
        background: #174A7E;
        color: white;
        border: none;
    }

    [data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 1px dashed #B8C9DC;
        border-radius: 10px;
        padding: 12px;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E3EAF2;
        padding: 16px;
        border-radius: 10px;
    }

    div[data-baseweb="tab-list"] {
        gap: 8px;
    }

    .footer {
        color: #91A0B1;
        font-size: 12px;
        text-align: center;
        padding: 20px 0;
    }

    #MainMenu, footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# =========================
# БАЗА ДАННЫХ
# =========================

def init_database():
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                normal_score REAL NOT NULL,
                osteoporosis_score REAL NOT NULL
            )
        """)
        connection.commit()


def save_analysis(filename, prediction, normal, osteoporosis):
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            INSERT INTO analyses
            (date, filename, prediction, normal_score, osteoporosis_score)
            VALUES (?, ?, ?, ?, ?)
        """, (
            datetime.now().strftime("%d.%m.%Y %H:%M"),
            filename,
            prediction,
            normal,
            osteoporosis
        ))
        connection.commit()


def get_history():
    with sqlite3.connect(DB_PATH) as connection:
        return connection.execute("""
            SELECT date, filename, prediction,
                   normal_score, osteoporosis_score
            FROM analyses
            ORDER BY id DESC
        """).fetchall()


init_database()


# =========================
# ЗАГРУЗКА МОДЕЛИ
# =========================

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Файл модели не найден: {MODEL_PATH}"
        )

    return torch.jit.load(
        str(MODEL_PATH),
        map_location="cpu"
    ).eval()


try:
    model = load_model()
    model_ready = True
except Exception as error:
    model_ready = False
    model_error = str(error)


# =========================
# БОКОВАЯ НАВИГАЦИЯ
# =========================

with st.sidebar:

    st.markdown(
        '<div class="brand">KNEE AI</div>'
        '<div class="brand-subtitle">АНАЛИЗ МЕДИЦИНСКИХ ИЗОБРАЖЕНИЙ</div>',
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "НАВИГАЦИЯ",
        [
            "Анализ снимка",
            "История анализов",
            "О модели"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("**Состояние системы**")

    if model_ready:
        st.success("Модель загружена")
    else:
        st.error("Ошибка загрузки модели")

    st.divider()

    st.caption("Архитектура: ResNet18")
    st.caption("Размер входа: 224 × 224")
    st.caption("Среда: PyTorch")


# =========================
# ПРОВЕРКА МОДЕЛИ
# =========================

if not model_ready:
    st.error("Не удалось загрузить модель.")
    st.code(model_error)
    st.stop()


# =========================
# СТРАНИЦА АНАЛИЗА
# =========================

if page == "Анализ снимка":

    st.markdown(
        '<div class="page-title">Анализ снимка</div>'
        '<div class="page-subtitle">'
        'Загрузка рентгеновского изображения и классификация моделью'
        '</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.05, 0.95], gap="large")

    with left:

        st.markdown(
            '<div class="section-title">Изображение</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Выберите изображение",
            type=["jpg", "jpeg", "png"],
            help="Поддерживаются форматы JPG, JPEG и PNG."
        )

        image = None

        if uploaded_file is not None:

            try:
                image = Image.open(uploaded_file).convert("RGB")

                # =========================
                # ОГРАНИЧЕНИЕ РАЗМЕРА СНИМКА
                # =========================

                preview_image = image.copy()

                preview_image.thumbnail(
                    (450, 280),
                    Image.Resampling.LANCZOS
                )

                # Ограниченная область отображения
                st.markdown("""
                <style>
                    div[data-testid="stImage"] {
                        height: 300px !important;
                        max-height: 300px !important;
                        display: flex;
                        align-items: center;
                        justify-content: center;
                        overflow: hidden;
                    }

                    div[data-testid="stImage"] img {
                        max-height: 270px !important;
                        max-width: 100% !important;
                        width: auto !important;
                        height: auto !important;
                        object-fit: contain !important;
                    }
                </style>
                """, unsafe_allow_html=True)

                st.image(
                    preview_image,
                    caption=uploaded_file.name,
                    width=450
                )

            except Exception:
                st.error("Не удалось открыть изображение.")
                st.stop()

        else:
            st.markdown("""
                <div class="panel">
                    <div style="text-align:center; padding:35px 5px;">
                        <div style="font-size:16px; font-weight:600; color:#345675;">
                            Загрузите рентгеновский снимок
                        </div>
                        <div style="font-size:13px; color:#8999AA; margin-top:8px;">
                            После загрузки изображение появится здесь
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

        analyze_button = st.button(
            "Начать анализ",
            use_container_width=True,
            disabled=uploaded_file is None
        )

    with right:

        st.markdown(
            '<div class="section-title">Результат анализа</div>',
            unsafe_allow_html=True
        )

        if analyze_button and image is not None:

            with st.spinner("Выполняется анализ изображения..."):

                try:
                    tensor = transform(image).unsqueeze(0)

                    with torch.no_grad():
                        output = model(tensor)
                        probabilities = torch.softmax(
                            output, dim=1
                        )[0]

                    predicted_index = int(
                        probabilities.argmax().item()
                    )

                    prediction = CLASSES[predicted_index]

                    normal = float(probabilities[0].item())
                    osteoporosis = float(probabilities[1].item())

                    save_analysis(
                        uploaded_file.name,
                        prediction,
                        normal * 100,
                        osteoporosis * 100
                    )

                    st.session_state["last_result"] = {
                        "prediction": prediction,
                        "normal": normal,
                        "osteoporosis": osteoporosis,
                        "filename": uploaded_file.name
                    }

                except Exception as error:
                    st.error("Ошибка во время анализа.")
                    st.exception(error)

        result = st.session_state.get("last_result")

        if result:

            st.markdown('<div class="panel">', unsafe_allow_html=True)

            st.markdown(
                '<div class="result-label">ПРЕДСКАЗАННЫЙ КЛАСС</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f'<div class="result-value">{result["prediction"]}</div>',
                unsafe_allow_html=True
            )

            st.divider()

            st.markdown("**Распределение оценок модели**")

            st.write(
                f"Normal — {result['normal'] * 100:.2f}%"
            )
            st.progress(result["normal"])

            st.write(
                f"Osteoporosis — {result['osteoporosis'] * 100:.2f}%"
            )
            st.progress(result["osteoporosis"])

            st.markdown('</div>', unsafe_allow_html=True)

            st.caption(
                "Оценки классификатора не являются вероятностью "
                "наличия заболевания."
            )

        else:

            st.markdown("""
                <div class="panel">
                    <div style="color:#7D8FA3; font-size:14px;">
                        Результат появится после загрузки и анализа изображения.
                    </div>
                </div>
            """, unsafe_allow_html=True)


# =========================
# СТРАНИЦА ИСТОРИИ
# =========================

elif page == "История анализов":

    st.markdown(
        '<div class="page-title">История анализов</div>'
        '<div class="page-subtitle">'
        'Список ранее выполненных классификаций'
        '</div>',
        unsafe_allow_html=True
    )

    history = get_history()

    if history:

        st.markdown(
            f"Всего выполнено анализов: **{len(history)}**"
        )

        for item in history:

            date, filename, prediction, normal, osteoporosis = item

            with st.container(border=True):

                col1, col2 = st.columns([2, 1])

                with col1:
                    st.markdown(f"**{filename}**")
                    st.caption(date)

                with col2:
                    st.markdown(f"**{prediction}**")

                st.caption(
                    f"Normal: {normal:.2f}%  |  "
                    f"Osteoporosis: {osteoporosis:.2f}%"
                )

    else:
        st.info("История анализов пока пуста.")


# =========================
# СТРАНИЦА О МОДЕЛИ
# =========================

elif page == "О модели":

    st.markdown(
        '<div class="page-title">Информация о модели</div>'
        '<div class="page-subtitle">'
        'Технические характеристики и результаты экспериментального обучения'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Архитектура", "ResNet18")
    col2.metric("Размер изображения", "224 × 224")
    col3.metric("Эпохи обучения", "5")

    st.subheader("Назначение")

    st.write("""
    В проекте используется сверточная нейронная сеть ResNet18.
    Модель обучена классифицировать рентгеновские изображения
    коленного сустава по двум классам: Normal и Osteoporosis.
    """)

    st.subheader("Данные обучения")

    data1, data2 = st.columns(2)

    data1.metric("Обучающая выборка", "1 259 изображений")
    data2.metric("Проверочная выборка", "314 изображений")

    st.subheader("Результаты экспериментального обучения")

    st.metric(
        "Точность на проверочной выборке",
        "90,13%"
    )

    st.caption("""
    Показатель получен на одной проверочной выборке.
    Он не подтверждает клиническую точность модели
    и не является результатом независимого медицинского исследования.
    """)

    st.subheader("Технологии проекта")

    st.markdown("""
    - Python — язык программирования.
    - PyTorch — выполнение модели.
    - ResNet18 — архитектура нейронной сети.
    - Streamlit — веб-интерфейс.
    - SQLite — хранение истории анализов.
    - Pillow и Torchvision — обработка изображений.
    """)


# =========================
# ПРЕДУПРЕЖДЕНИЕ И ПОДВАЛ
# =========================

st.divider()

st.warning(
    "Knee AI — учебный экспериментальный проект. "
    "Система не является медицинским диагностическим инструментом. "
    "Результаты нельзя использовать для постановки диагноза "
    "или принятия медицинских решений."
)

st.markdown(
    '<div class="footer">KNEE AI · Учебный проект</div>',
    unsafe_allow_html=True
)
