import os
import json
import pandas as pd
import streamlit as st
import plotly.express as px

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


# =====================================================
# 1. CONFIGURATION
# =====================================================

load_dotenv()

st.set_page_config(
    page_title="FeedbackLoop AI",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 2rem;
    }

    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }

    .stButton button {
        border-radius: 8px;
        font-weight: 600;
    }

    h1, h2, h3 {
        color: #172554;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# 2. PYDANTIC DATA VALIDATION
# =====================================================

class FeedbackAnalysis(BaseModel):

    sentiment: Literal[
        "Positive",
        "Negative",
        "Neutral"
    ]

    category: str

    summary: str

    priority: Literal[
        "High",
        "Medium",
        "Low"
    ]

    action_item: str

    reasoning: str


# =====================================================
# 3. AI ANALYZER
# =====================================================

def get_llm():

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        return None

    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=api_key
    )


def analyze_feedback(feedback_text):

    llm = get_llm()

    if llm is None:
        raise ValueError(
            "OPENAI_API_KEY is missing. Add it to your .env file."
        )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an expert customer feedback analyst.

            Analyze customer feedback and extract:

            1. Sentiment: Positive, Negative or Neutral.
            2. Category: Main issue or feedback area.
            3. Summary: Short explanation of the feedback.
            4. Priority: High, Medium or Low.
            5. Action item: Recommended action for the product team.
            6. Reasoning: Explain why the priority was assigned.

            Priority guidelines:

            High:
            Critical bugs, security issues, payment failures,
            data loss or widespread service disruptions.

            Medium:
            Recurring usability problems, feature requests,
            performance issues and moderate customer frustrations.

            Low:
            Minor suggestions, compliments and cosmetic improvements.

            Return only structured information matching the
            requested schema.
            """
        ),
        (
            "human",
            "Analyze this customer feedback:\n\n{feedback}"
        )
    ])

    structured_llm = llm.with_structured_output(
        FeedbackAnalysis
    )

    chain = prompt | structured_llm

    result = chain.invoke({
        "feedback": feedback_text
    })

    return result.model_dump()


# =====================================================
# 4. SESSION STATE
# =====================================================

if "feedback_data" not in st.session_state:
    st.session_state.feedback_data = pd.DataFrame(
        columns=[
            "feedback",
            "sentiment",
            "category",
            "summary",
            "priority",
            "action_item",
            "reasoning"
        ]
    )


# =====================================================
# 5. SIDEBAR
# =====================================================

st.sidebar.title("🔄 FeedbackLoop AI")

st.sidebar.caption(
    "Automated Customer Sentiment & Action Item Engine"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analyze Feedback",
        "Feedback Board",
        "Analytics",
        "About"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "AI-powered customer feedback intelligence."
)


# =====================================================
# 6. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("📊 Feedback Intelligence Dashboard")

    st.write(
        "Transform unstructured customer feedback "
        "into actionable product insights."
    )

    df = st.session_state.feedback_data

    total = len(df)

    positive = (
        len(df[df["sentiment"] == "Positive"])
        if total else 0
    )

    negative = (
        len(df[df["sentiment"] == "Negative"])
        if total else 0
    )

    neutral = (
        len(df[df["sentiment"] == "Neutral"])
        if total else 0
    )

    high_priority = (
        len(df[df["priority"] == "High"])
        if total else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Feedback", total)

    col2.metric("Positive", positive)

    col3.metric("Negative", negative)

    col4.metric("High Priority", high_priority)

    st.divider()

    if total == 0:

        st.info(
            "No feedback analysed yet. "
            "Go to Analyze Feedback to get started."
        )

    else:

        left, right = st.columns(2)

        with left:

            st.subheader("Sentiment Distribution")

            sentiment_counts = (
                df["sentiment"]
                .value_counts()
                .reset_index()
            )

            sentiment_counts.columns = [
                "Sentiment",
                "Count"
            ]

            fig = px.pie(
                sentiment_counts,
                names="Sentiment",
                values="Count",
                hole=0.5,
                title="Customer Sentiment"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.subheader("Priority Distribution")

            priority_counts = (
                df["priority"]
                .value_counts()
                .reset_index()
            )

            priority_counts.columns = [
                "Priority",
                "Count"
            ]

            fig = px.bar(
                priority_counts,
                x="Priority",
                y="Count",
                title="Feedback Priority"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Recent Feedback")

        st.dataframe(
            df.tail(10),
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# 7. ANALYZE FEEDBACK
# =====================================================

elif page == "Analyze Feedback":

    st.title("🧠 Analyze Customer Feedback")

    st.write(
        "Upload customer feedback or enter it manually. "
        "GPT-4o-mini will analyze and categorize it."
    )

    tab1, tab2 = st.tabs([
        "Manual Input",
        "CSV Upload"
    ])

    # -------------------------------------------------
    # MANUAL INPUT
    # -------------------------------------------------

    with tab1:

        feedback_text = st.text_area(
            "Enter customer feedback",
            placeholder=(
                "Example: The application keeps crashing "
                "when I try to make payments."
            ),
            height=150
        )

        if st.button(
            "Analyze Feedback",
            type="primary",
            key="manual_analyze"
        ):

            if not feedback_text.strip():

                st.warning("Please enter some feedback.")

            else:

                with st.spinner(
                    "AI is analyzing customer feedback..."
                ):

                    try:

                        result = analyze_feedback(
                            feedback_text
                        )

                        new_row = {
                            "feedback": feedback_text,
                            **result
                        }

                        st.session_state.feedback_data = (
                            pd.concat(
                                [
                                    st.session_state.feedback_data,
                                    pd.DataFrame([new_row])
                                ],
                                ignore_index=True
                            )
                        )

                        st.success(
                            "Feedback analyzed successfully!"
                        )

                        st.json(result)

                    except Exception as e:

                        st.error(
                            f"Analysis failed: {str(e)}"
                        )

    # -------------------------------------------------
    # CSV UPLOAD
    # -------------------------------------------------

    with tab2:

        uploaded_file = st.file_uploader(
            "Upload customer feedback CSV",
            type=["csv"]
        )

        if uploaded_file:

            try:

                uploaded_df = pd.read_csv(
                    uploaded_file
                )

                st.write("CSV Preview")

                st.dataframe(
                    uploaded_df.head(),
                    use_container_width=True
                )

                column = st.selectbox(
                    "Select feedback column",
                    uploaded_df.columns
                )

                limit = st.number_input(
                    "Maximum feedback records to analyze",
                    min_value=1,
                    max_value=100,
                    value=10
                )

                if st.button(
                    "Analyze CSV",
                    type="primary"
                ):

                    feedback_list = (
                        uploaded_df[column]
                        .dropna()
                        .astype(str)
                        .head(int(limit))
                        .tolist()
                    )

                    if not feedback_list:

                        st.warning(
                            "No feedback records found."
                        )

                    else:

                        progress = st.progress(0)

                        results = []

                        for index, feedback in enumerate(
                            feedback_list
                        ):

                            try:

                                analysis = analyze_feedback(
                                    feedback
                                )

                                results.append({
                                    "feedback": feedback,
                                    **analysis
                                })

                            except Exception as e:

                                st.warning(
                                    f"Record {index + 1} failed: {e}"
                                )

                            progress.progress(
                                (index + 1) / len(feedback_list)
                            )

                        if results:

                            new_df = pd.DataFrame(results)

                            st.session_state.feedback_data = (
                                pd.concat(
                                    [
                                        st.session_state.feedback_data,
                                        new_df
                                    ],
                                    ignore_index=True
                                )
                            )

                            st.success(
                                f"Successfully analyzed "
                                f"{len(results)} feedback records."
                            )

                            st.dataframe(
                                new_df,
                                use_container_width=True
                            )

            except Exception as e:

                st.error(
                    f"Could not read CSV file: {e}"
                )


# =====================================================
# 8. KANBAN FEEDBACK BOARD
# =====================================================

elif page == "Feedback Board":

    st.title("📋 Customer Feedback Board")

    df = st.session_state.feedback_data

    if df.empty:

        st.info(
            "No analyzed feedback available. "
            "Analyze some feedback first."
        )

    else:

        col1, col2, col3 = st.columns(3)

        priorities = [
            ("High", col1),
            ("Medium", col2),
            ("Low", col3)
        ]

        for priority, column in priorities:

            with column:

                st.subheader(
                    f"{priority} Priority"
                )

                filtered = df[
                    df["priority"] == priority
                ]

                st.caption(
                    f"{len(filtered)} items"
                )

                for _, row in filtered.iterrows():

                    with st.container(border=True):

                        st.markdown(
                            f"**{row['category']}**"
                        )

                        st.write(
                            row["summary"]
                        )

                        st.caption(
                            f"Sentiment: {row['sentiment']}"
                        )

                        st.info(
                            f"Action: {row['action_item']}"
                        )


# =====================================================
# 9. ANALYTICS
# =====================================================

elif page == "Analytics":

    st.title("📈 Feedback Analytics")

    df = st.session_state.feedback_data

    if df.empty:

        st.info(
            "Analyze feedback to generate analytics."
        )

    else:

        st.subheader("Category Breakdown")

        category_counts = (
            df["category"]
            .value_counts()
            .reset_index()
        )

        category_counts.columns = [
            "Category",
            "Count"
        ]

        fig = px.bar(
            category_counts,
            x="Category",
            y="Count",
            title="Feedback by Category"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Sentiment by Category")

        fig = px.histogram(
            df,
            x="category",
            color="sentiment",
            barmode="group",
            title="Sentiment Across Categories"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Priority by Category")

        fig = px.histogram(
            df,
            x="category",
            color="priority",
            barmode="group"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Download analyzed data.

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Analysis CSV",
            data=csv,
            file_name="feedbackloop_analysis.csv",
            mime="text/csv"
        )


# =====================================================
# 10. ABOUT
# =====================================================

elif page == "About":

    st.title("About FeedbackLoop AI")

    st.markdown("""
    ### Automated Customer Sentiment & Action Item Engine

    FeedbackLoop AI helps product teams transform large
    volumes of unstructured customer feedback into
    structured, actionable insights.

    **Core Features**

    - Automated sentiment analysis.
    - AI-powered categorization.
    - Feedback summarization.
    - Priority classification.
    - Recommended action items.
    - CSV ingestion.
    - Interactive analytics.
    - Kanban-style feedback management.

    **Technology Stack**

    - Python
    - Streamlit
    - LangChain
    - OpenAI GPT-4o-mini
    - Pydantic
    - Pandas
    - Plotly

    **Mission**

    Reduce data noise and help product teams make
    better decisions using customer feedback.
    """)

    st.success(
        "Turning customer voices into product intelligence."
    )


# =====================================================
# 11. FOOTER
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "FeedbackLoop AI | Built with Python and AI"
)
```
