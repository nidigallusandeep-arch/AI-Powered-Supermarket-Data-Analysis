
import streamlit as st
import pandas as pd
from openai import OpenAI
import os

# App Configuration
st.set_page_config(
    page_title="Supermarket Data Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Supermarket Data Analysis App")
st.write("Upload your CSV file and ask questions about your data.")

# OpenAI API Configuration
api_key = st.sidebar.text_input(
    "Enter OpenAI API Key",
    type="password"
)

# CSV File Upload
uploaded_file = st.file_uploader(
    "Upload Supermarket CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    # Load CSV
    df = pd.read_csv(uploaded_file)

    st.success("CSV File Uploaded Successfully!")

    # Dataset Information
    st.subheader("📋 Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    # Display Dataset
    st.subheader("📑 Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    # Dataset Statistics
    with st.expander("View Dataset Statistics"):
        st.write(df.describe(include="all"))

    # AI Analysis Section
    st.subheader("🤖 AI Data Analysis")

    question = st.text_area(
        "Ask your question:",
        placeholder="Example: Which product has the highest sales?"
    )

    if st.button("Analyze Data"):

        if not api_key:
            st.error("Please enter your OpenAI API Key.")

        elif not question.strip():
            st.warning("Please enter a question.")

        else:
            try:
                client = OpenAI(api_key=api_key)

                # Convert dataset to prompt-friendly format
                csv_text = df.head(30).to_csv(index=False)

                prompt = f"""
You are an expert data analyst.

Analyze the following supermarket dataset.

Dataset Preview:
{csv_text}

Dataset Shape: {df.shape}
Columns: {list(df.columns)}
Missing Values:
{df.isnull().sum().to_string()}

User Question:
{question}

Provide:
1. Direct Answer
2. Detailed Explanation
3. Important Insights
4. Recommendations

Use only the available dataset information.
If the sample data is insufficient, clearly mention it.
"""

                with st.spinner("AI is analyzing your data..."):

                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],
                        temperature=0.3
                    )

                    answer = response.choices[0].message.content

                st.subheader("📈 Analysis Result")
                st.markdown(answer)

            except Exception as e:
                st.error(f"Error: {str(e)}")

else:
    st.info("Please upload a supermarket CSV file to get started.")
