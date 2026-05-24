import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

st.set_page_config(page_title="EduPro Forecasting", layout="wide")

st.title("📊 Predictive Modeling for Course Demand and Revenue Forecasting on EduPro")
st.write("This dashboard predicts course demand and revenue using EduPro platform data.")

@st.cache_data
def load_data():
    file = "file = "edupro_project/EduPro Online Platform.xlsx""
    users = pd.read_excel(file, sheet_name="Users")
    teachers = pd.read_excel(file, sheet_name="Teachers")
    courses = pd.read_excel(file, sheet_name="Courses")
    transactions = pd.read_excel(file, sheet_name="Transactions")
    return users, teachers, courses, transactions

users, teachers, courses, transactions = load_data()

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "Dataset Overview",
    "Course Demand Prediction",
    "Revenue Forecast",
    "Category Comparison",
    "Feature Importance",
    "Executive Summary"
])

# Clean column names
for df in [users, teachers, courses, transactions]:
    df.columns = df.columns.str.strip()

# Merge data
data = transactions.merge(courses, on="CourseID", how="left")
if "TeacherID" in data.columns and "TeacherID" in teachers.columns:
    data = data.merge(teachers, on="TeacherID", how="left")

# Course level aggregation
course_data = data.groupby("CourseID").agg(
    Enrollment_Count=("TransactionID", "count"),
    Course_Revenue=("Amount", "sum")
).reset_index()

course_data = course_data.merge(courses, on="CourseID", how="left")

# Fill missing values
course_data = course_data.fillna(0)

# Basic feature engineering
if "CoursePrice" in course_data.columns:
    course_data["Price_Band"] = pd.cut(
        course_data["CoursePrice"],
        bins=3,
        labels=["Low", "Medium", "High"]
    )
else:
    course_data["CoursePrice"] = 0
    course_data["Price_Band"] = "Low"

if "CourseDuration" not in course_data.columns:
    course_data["CourseDuration"] = 0

if "CourseRating" not in course_data.columns:
    course_data["CourseRating"] = 0

# Model data
features = ["CoursePrice", "CourseDuration", "CourseRating"]
X = course_data[features]
y_demand = course_data["Enrollment_Count"]
y_revenue = course_data["Course_Revenue"]

def train_model(y):
    if len(course_data) < 5:
        model = RandomForestRegressor(random_state=42)
        model.fit(X, y)
        return model, None, None, None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42)
    }

    results = []
    best_model = None
    best_score = -999

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)

        results.append([name, mae, rmse, r2])

        if r2 > best_score:
            best_score = r2
            best_model = model

    results_df = pd.DataFrame(results, columns=["Model", "MAE", "RMSE", "R2 Score"])
    return best_model, results_df, X_test, y_test

demand_model, demand_results, _, _ = train_model(y_demand)
revenue_model, revenue_results, _, _ = train_model(y_revenue)

if page == "Dataset Overview":
    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Users", len(users))
    col2.metric("Teachers", len(teachers))
    col3.metric("Courses", len(courses))
    col4.metric("Transactions", len(transactions))

    st.subheader("Courses Data")
    st.dataframe(courses.head())

    st.subheader("Transactions Data")
    st.dataframe(transactions.head())

elif page == "Course Demand Prediction":
    st.header("Course Demand Prediction Dashboard")

    col1, col2, col3 = st.columns(3)
    price = col1.number_input("Course Price", min_value=0, value=1000)
    duration = col2.number_input("Course Duration", min_value=0, value=10)
    rating = col3.slider("Course Rating", 0.0, 5.0, 4.0)

    input_data = pd.DataFrame([[price, duration, rating]], columns=features)
    prediction = demand_model.predict(input_data)[0]

    st.success(f"Predicted Enrollment Count: {int(prediction)}")

    fig = px.bar(
        course_data.sort_values("Enrollment_Count", ascending=False).head(10),
        x="CourseID",
        y="Enrollment_Count",
        title="Top Courses by Enrollment"
    )
    st.plotly_chart(fig, use_container_width=True)

    if demand_results is not None:
        st.subheader("Demand Model Evaluation")
        st.dataframe(demand_results)

elif page == "Revenue Forecast":
    st.header("Revenue Forecast Visualization")

    col1, col2, col3 = st.columns(3)
    price = col1.number_input("Course Price", min_value=0, value=1000, key="rev_price")
    duration = col2.number_input("Course Duration", min_value=0, value=10, key="rev_duration")
    rating = col3.slider("Course Rating", 0.0, 5.0, 4.0, key="rev_rating")

    input_data = pd.DataFrame([[price, duration, rating]], columns=features)
    prediction = revenue_model.predict(input_data)[0]

    st.success(f"Predicted Course Revenue: ₹{prediction:,.2f}")

    fig = px.bar(
        course_data.sort_values("Course_Revenue", ascending=False).head(10),
        x="CourseID",
        y="Course_Revenue",
        title="Top Courses by Revenue"
    )
    st.plotly_chart(fig, use_container_width=True)

    if revenue_results is not None:
        st.subheader("Revenue Model Evaluation")
        st.dataframe(revenue_results)

elif page == "Category Comparison":
    st.header("Category Level Demand and Revenue Comparison")

    if "CourseCategory" in course_data.columns:
        category_data = course_data.groupby("CourseCategory").agg(
            Total_Enrollments=("Enrollment_Count", "sum"),
            Total_Revenue=("Course_Revenue", "sum")
        ).reset_index()

        fig1 = px.bar(category_data, x="CourseCategory", y="Total_Enrollments",
                      title="Category-wise Demand")
        st.plotly_chart(fig1, use_container_width=True)

        fig2 = px.bar(category_data, x="CourseCategory", y="Total_Revenue",
                      title="Category-wise Revenue")
        st.plotly_chart(fig2, use_container_width=True)

        st.dataframe(category_data)
    else:
        st.warning("CourseCategory column not found in dataset.")

elif page == "Feature Importance":
    st.header("Feature Importance Explorer")

    if hasattr(demand_model, "feature_importances_"):
        importance = pd.DataFrame({
            "Feature": features,
            "Importance": demand_model.feature_importances_
        })

        fig = px.bar(importance, x="Feature", y="Importance",
                     title="Demand Prediction Feature Importance")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(importance)
    else:
        st.info("Feature importance is available for tree-based models.")

elif page == "Executive Summary":
    st.header("Executive Summary")

    st.write("""
    This project uses EduPro historical course, teacher, user and transaction data
    to predict future course demand and revenue.

    The system helps EduPro:
    - Identify courses with high enrollment potential
    - Forecast revenue at course and category level
    - Understand important factors affecting demand
    - Support pricing, course launch and instructor planning decisions

    Machine learning models used:
    - Linear Regression
    - Random Forest Regressor
    - Gradient Boosting Regressor

    Evaluation metrics:
    - MAE
    - RMSE
    - R2 Score
    """)

    st.success("EduPro can use this dashboard for data-driven course planning and revenue forecasting.")
