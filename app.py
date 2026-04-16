import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'models' / 'performance_model.joblib'
PREPROCESSOR_PATH = BASE_DIR / 'models' / 'preprocessor.joblib'
FEATURES_PATH = BASE_DIR / 'models' / 'model_features.joblib'
DATA_PATH = BASE_DIR / 'data' / 'employee_performance_data.csv'
OUTPUTS_DIR = BASE_DIR / 'outputs'

st.set_page_config(
    page_title='Employee Performance Predictor Pro',
    page_icon='📊',
    layout='wide',
    initial_sidebar_state='expanded'
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #0b1020 0%, #111827 40%, #f8fafc 40%, #f8fafc 100%);
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid rgba(15, 23, 42, 0.08);
        padding: 14px;
        border-radius: 18px;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.08);
    }
    .hero {
        background: linear-gradient(135deg, rgba(37,99,235,0.95), rgba(14,165,233,0.9));
        color: white;
        border-radius: 24px;
        padding: 28px;
        box-shadow: 0 16px 40px rgba(2,132,199,0.25);
        margin-bottom: 18px;
    }
    .section-card {
        background: white;
        border-radius: 22px;
        padding: 20px;
        border: 1px solid rgba(15, 23, 42, 0.08);
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
        margin-bottom: 16px;
    }
    .small-note {
        color: #cbd5e1;
        font-size: 0.95rem;
    }
    .pill {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 999px;
        margin-right: 8px;
        margin-bottom: 8px;
        background: rgba(255,255,255,0.15);
        border: 1px solid rgba(255,255,255,0.25);
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_assets():
    missing = [p.name for p in [MODEL_PATH, PREPROCESSOR_PATH, FEATURES_PATH, DATA_PATH] if not p.exists()]
    if missing:
        st.error(f"Missing required files: {', '.join(missing)}. Run `python main.py` first.")
        st.stop()

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model_features = joblib.load(FEATURES_PATH)
    df = pd.read_csv(DATA_PATH)
    return model, preprocessor, model_features, df


model, preprocessor, model_features, df = load_assets()


@st.cache_data
def get_summary(dataframe: pd.DataFrame):
    total_employees = int(len(dataframe))
    avg_score = float(dataframe['performance_score'].mean())
    high_perf_rate = float(dataframe['performance_label'].mean()) * 100
    avg_training = float(dataframe['training_hours'].mean())
    dept_perf = (
        dataframe.groupby('department')['performance_score']
        .mean()
        .sort_values(ascending=False)
        .round(2)
    )
    edu_perf = (
        dataframe.groupby('education_level')['performance_score']
        .mean()
        .sort_values(ascending=False)
        .round(2)
    )
    return total_employees, avg_score, high_perf_rate, avg_training, dept_perf, edu_perf


total_employees, avg_score, high_perf_rate, avg_training, dept_perf, edu_perf = get_summary(df)

with st.sidebar:
    st.markdown("## HR Analytics Suite")
    st.caption("Modern employee performance prediction app")
    page = st.radio(
        'Navigate',
        ['Overview', 'Predictor', 'Analytics', 'Dataset', 'About'],
        label_visibility='collapsed'
    )
    st.markdown('---')
    st.write('**Model used**')
    st.info('Random Forest Classifier trained on synthetic HR data')
    st.write('**Best for**')
    st.write('Student portfolio • Internship proof • HR analytics demo')

st.markdown(
    f"""
    <div class="hero">
        <h1 style="margin-bottom:8px;">Employee Performance Predictor</h1>
        <p style="font-size:1.05rem; max-width:850px;">
            A professional HR analytics web application that predicts employee performance, shows business insights,
            and demonstrates how data-driven decision making can support promotions, training, and workforce planning.
        </p>
        <div style="margin-top:10px;">
            <span class="pill">Synthetic HR Dataset</span>
            <span class="pill">Machine Learning Prediction</span>
            <span class="pill">Interactive Dashboard</span>
            <span class="pill">GitHub-Ready Student Project</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == 'Overview':
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Employees', f'{total_employees}')
    c2.metric('Avg Performance Score', f'{avg_score:.2f}')
    c3.metric('High Performer Rate', f'{high_perf_rate:.1f}%')
    c4.metric('Avg Training Hours', f'{avg_training:.1f}')

    left, right = st.columns([1.15, 0.85])
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader('What this web app does')
        st.write(
            'This application simulates a real HR analytics workflow: employee data is prepared, the model predicts '
            'whether an employee is likely to be a high performer, and the dashboard helps managers understand patterns '
            'across departments, education levels, and development activities.'
        )
        st.write(
            'Use the **Predictor** page to test one employee profile, the **Analytics** page to view charts, and the '
            '**Dataset** page to inspect the generated company data.'
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader('Top departments by average score')
        st.bar_chart(dept_perf)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader('Education-level comparison')
        st.bar_chart(edu_perf)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader('Quick business insights')
        best_dept = dept_perf.index[0]
        weakest_dept = dept_perf.index[-1]
        st.success(f'Highest average performance: **{best_dept}**')
        st.warning(f'Lowest average performance: **{weakest_dept}**')
        st.write('HR can use this view to prioritize training, promotion pipelines, and coaching support.')
        st.markdown('</div>', unsafe_allow_html=True)

elif page == 'Predictor':
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader('Predict employee performance')
    st.write('Fill the profile below. The model will predict whether the employee is likely to be a high performer.')

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.slider('Age', 21, 60, 30)
        experience_years = st.slider('Experience (Years)', 0, 35, 6)
        education_level = st.selectbox('Education Level', ['High School', 'Bachelor', 'Master', 'PhD'])
        department = st.selectbox('Department', ['Sales', 'HR', 'Engineering', 'Finance', 'Marketing', 'Operations'])

    with col2:
        salary = st.slider('Monthly Salary', 20000, 150000, 55000, step=1000)
        training_hours = st.slider('Training Hours', 0, 120, 24)
        projects_completed = st.slider('Projects Completed', 0, 20, 6)
        attendance_rate = st.slider('Attendance Rate (%)', 50, 100, 88)

    with col3:
        overtime_hours = st.slider('Overtime Hours / Month', 0, 60, 12)
        job_satisfaction = st.slider('Job Satisfaction (1-10)', 1, 10, 7)
        work_life_balance = st.slider('Work-Life Balance (1-10)', 1, 10, 7)
        last_promotion_years = st.slider('Years Since Last Promotion', 0, 10, 2)

    input_df = pd.DataFrame([
        {
            'age': age,
            'experience_years': experience_years,
            'education_level': education_level,
            'department': department,
            'salary': salary,
            'training_hours': training_hours,
            'projects_completed': projects_completed,
            'attendance_rate': attendance_rate,
            'overtime_hours': overtime_hours,
            'job_satisfaction': job_satisfaction,
            'work_life_balance': work_life_balance,
            'last_promotion_years': last_promotion_years,
        }
    ])

    st.dataframe(input_df, use_container_width=True)

    if st.button('Run Prediction', use_container_width=True):
        transformed = preprocessor.transform(input_df[model_features])
        prediction = int(model.predict(transformed)[0])
        probability = float(model.predict_proba(transformed)[0][1])

        a, b = st.columns([1, 1])
        with a:
            st.metric('High Performance Probability', f'{probability:.2%}')
            st.progress(probability)
        with b:
            if prediction == 1:
                st.success('Prediction Result: High Performer')
            else:
                st.warning('Prediction Result: Needs Improvement')

        st.subheader('HR recommendation')
        if probability >= 0.80:
            st.write('Strong candidate for leadership pipeline, rewards, and critical business responsibilities.')
        elif probability >= 0.60:
            st.write('Good performer with growth potential. Recommend mentoring, advanced training, and stretch assignments.')
        elif probability >= 0.40:
            st.write('Moderate performance profile. A focused development plan can improve outcomes.')
        else:
            st.write('Risk of low performance. HR should review training, engagement, manager support, and workload balance.')

        st.subheader('Interpreting this prediction')
        st.info(
            'In a real company, this prediction would not replace human judgment. It would support fair, data-informed '
            'decisions around development and performance management.'
        )
    st.markdown('</div>', unsafe_allow_html=True)

elif page == 'Analytics':
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader('Department performance chart')
        chart_path = OUTPUTS_DIR / 'avg_performance_by_department.png'
        if chart_path.exists():
            st.image(str(chart_path), use_container_width=True)
        else:
            st.bar_chart(dept_perf)
        st.markdown('</div>', unsafe_allow_html=True)

    with r1c2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader('Confusion matrix')
        cm_path = OUTPUTS_DIR / 'confusion_matrix.png'
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
        else:
            st.write('Run `python main.py` to generate the confusion matrix image.')
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader('Key metrics from latest run')
    metrics_path = OUTPUTS_DIR / 'metrics.csv'
    summary_path = OUTPUTS_DIR / 'run_summary.csv'
    col_a, col_b = st.columns(2)
    if metrics_path.exists():
        metrics_df = pd.read_csv(metrics_path)
        with col_a:
            st.dataframe(metrics_df, use_container_width=True)
    if summary_path.exists():
        summary_df = pd.read_csv(summary_path)
        with col_b:
            st.dataframe(summary_df, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

elif page == 'Dataset':
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader('Employee dataset preview')
    st.write('This is the synthetic company dataset used to train and test the model.')
    st.dataframe(df.head(20), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    p1, p2, p3 = st.columns(3)
    p1.metric('Departments', df['department'].nunique())
    p2.metric('Education Levels', df['education_level'].nunique())
    p3.metric('High Performer Count', int(df['performance_label'].sum()))

elif page == 'About':
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader('About this project')
    st.write(
        'This project is designed for students who want an industry-oriented data analytics and machine learning '
        'portfolio project. It demonstrates synthetic data generation, preprocessing, model training, evaluation, '
        'business insight extraction, and frontend presentation using Streamlit.'
    )
    st.write('**Tech stack:** Python, Pandas, Scikit-learn, Matplotlib, Streamlit, Joblib')
    st.write('**Use case:** HR analytics, employee development planning, performance forecasting demo')
    st.write('**Note:** This dataset is synthetic and meant for learning and portfolio building.')
    st.markdown('</div>', unsafe_allow_html=True)
