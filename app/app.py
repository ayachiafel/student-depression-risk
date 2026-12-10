import streamlit as st


def main() -> None:
    st.set_page_config(page_title="Student Depression Risk", layout="centered")
    st.title("Student Depression Risk Prediction")
    st.info("Model belum dimuat. Silakan latih model di notebooks/02_modeling.ipynb atau src/ terlebih dahulu.")


if __name__ == "__main__":
    main()
