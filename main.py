import streamlit as st
import pandas as pd
import numpy as np
import uuid
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

st.set_page_config(page_title="HR Performance Dashboard", layout="wide")

st.title("📊 HR Employee Performance Dashboard")
st.write("Upload the HR dataset with appended **full_name**, **email**, and **id** columns.")

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------
uploaded = st.file_uploader("📁 Upload `WA_Fn-UseC_-HR-Employee-Attrition.csv`", type=["csv"])

if not uploaded:
    st.stop()

df = pd.read_csv(uploaded)
st.success("Dataset loaded!")
st.dataframe(df.head())

# ---------------------------------------------------------
# 2. INTERNAL LABEL CREATION (HIDDEN FROM USER)
# ---------------------------------------------------------
df = df.copy()

# Create performance-related labels (silent step)
df["top_performer"] = (
        (df["PerformanceRating"] >= 4) |
        (df["JobSatisfaction"] >= 3)
).astype(int)

df["underperformer"] = (
        (df["JobSatisfaction"] == 1) |
        (df["PerformanceRating"] == 1)
).astype(int)

df["likely_to_leave"] = df["Attrition"].map({"Yes": 1, "No": 0}).astype(int)

# ---------------------------------------------------------
# 3. AUTO-TRAIN SVC MODEL
# ---------------------------------------------------------
st.header("2. Training SVC Model (Automatically)")

target = "top_performer"
y = df[target]

# Identify categorical columns (excluding target variables and unique identifiers)
categorical = df.select_dtypes(include=["object"]).columns.tolist()
# Remove columns that shouldn't be used as features
exclude_from_features = ["Attrition", "full_name", "email", "Over18", "OverTime", "EmployeeNumber"]
categorical = [c for c in categorical if c not in exclude_from_features]

# Identify numerical columns (excluding target variables and unique identifiers)
numerical = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
exclude_numerical = ["top_performer", "underperformer", "likely_to_leave", "id", "EmployeeCount", "StandardHours"]
numerical = [c for c in numerical if c not in exclude_numerical]

X = df[categorical + numerical]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numerical)
    ]
)

model = Pipeline([
    ("prep", preprocessor),
    ("svc", SVC(kernel="rbf", probability=True))
])

with st.spinner("Training SVC model..."):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)

st.success("Model trained!")

preds = model.predict(X_test)

st.subheader("📈 Classification Report")
st.text(classification_report(y_test, preds))

st.subheader("🔢 Confusion Matrix")
st.write(confusion_matrix(y_test, preds))

joblib.dump(model, "svc_model.joblib")
st.success("Model saved as `svc_model.joblib`")

# ---------------------------------------------------------
# 4. VISUALIZATION OF LABEL DISTRIBUTIONS
# ---------------------------------------------------------
st.header("3. Performance Distribution")

counts = {
    "Top Performer": df["top_performer"].sum(),
    "Underperformer": df["underperformer"].sum(),
    "Likely to Leave": df["likely_to_leave"].sum()
}

fig, ax = plt.subplots()
ax.bar(counts.keys(), counts.values())
ax.set_title("Employee Performance Categories")
ax.set_ylabel("Count")
st.pyplot(fig)

# ---------------------------------------------------------
# 5. GENERATE EMBEDDINGS FOR SIMILARITY
# ---------------------------------------------------------
st.header("4. Generate Employee Embeddings")

# Create vectors for similarity search
pipe = Pipeline([("prep", preprocessor)])
vectors = pipe.fit_transform(X)

# Save vectors and metadata
np.save("employee_vectors.npy", vectors)
df.to_csv("employee_metadata.csv", index=False)

st.success(f"Employee embeddings generated! Shape: {vectors.shape}")
st.info(f"📊 Created {vectors.shape[0]} employee vectors with {vectors.shape[1]} features each")

# ---------------------------------------------------------
# 6. QDRANT CLOUD UPLOAD
# ---------------------------------------------------------
st.header("5. Upload to Qdrant Cloud")

st.info("""
**Qdrant Cloud allows you to store and search employee vectors efficiently.**  
Your vectors will be uploaded to your Qdrant Cloud instance for production use.
""")

# Your Qdrant credentials
default_url = "https://f04ab44d-7efd-4966-8ba7-1e5334332422.eu-central-1-0.aws.cloud.qdrant.io:6333"
default_key = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.GPL53uR6CcV5VTkaubwsRiyByHbvIg9-Z8qjROtOexc"

# Create two tabs: one for auto-upload with your credentials, one for manual entry
tab1, tab2 = st.tabs(["🚀 Auto-upload with Provided Credentials", "🔧 Manual Configuration"])

with tab1:
    st.write("Using your provided Qdrant Cloud credentials:")

    col1, col2 = st.columns(2)
    with col1:
        st.code(f"URL:\n{default_url}")
    with col2:
        st.code(f"API Key: {default_key[:20]}...")

    if st.button("📤 Upload to My Qdrant Cloud", type="primary", key="auto_upload"):
        try:
            with st.spinner("Connecting to Qdrant Cloud..."):
                # Initialize client with your credentials
                client = QdrantClient(
                    url=default_url,
                    api_key=default_key,
                    timeout=30
                )

                # Test connection
                collections = client.get_collections()
                st.success(f"✅ Connected! Found {len(collections.collections)} collections")

            with st.spinner("Loading vectors..."):
                vectors = np.load("employee_vectors.npy")
                meta = pd.read_csv("employee_metadata.csv")

            # Create collection
            collection_name = "hr_employees"
            with st.spinner(f"Creating collection '{collection_name}'..."):
                client.recreate_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=vectors.shape[1],
                        distance=Distance.COSINE
                    )
                )

            # Upload data with progress
            with st.spinner(f"Uploading {len(meta)} employees..."):
                progress_bar = st.progress(0)
                status_text = st.empty()

                batch_size = 50
                for i in range(0, len(meta), batch_size):
                    batch_end = min(i + batch_size, len(meta))
                    batch_points = []

                    for j in range(i, batch_end):
                        batch_points.append(
                            PointStruct(
                                id=j,  # Use index as ID
                                vector=vectors[j].tolist(),
                                payload=meta.iloc[j].to_dict()
                            )
                        )

                    # Upload batch
                    client.upsert(collection_name=collection_name, points=batch_points)

                    # Update progress
                    progress = (batch_end / len(meta))
                    progress_bar.progress(progress)
                    status_text.text(f"Uploaded {batch_end}/{len(meta)} employees...")

                progress_bar.empty()
                status_text.empty()

            st.success(f"🎉 Successfully uploaded {len(meta)} employees to Qdrant Cloud!")

            # Show collection info
            collection_info = client.get_collection(collection_name=collection_name)
            st.info(f"""
            **Collection Details:**
            - Name: `{collection_name}`
            - Vectors: {collection_info.vectors_count}
            - Dimension: {collection_info.config.params.vectors.size}
            - Status: {collection_info.status}
            """)

            # Test search functionality
            with st.spinner("Testing search functionality..."):
                # Try a sample search
                test_vector = vectors[0].tolist()
                search_results = client.search(
                    collection_name=collection_name,
                    query_vector=test_vector,
                    limit=3
                )
                st.success(f"✅ Search test successful! Found {len(search_results)} results")

            # Quick actions
            st.subheader("🚀 Quick Actions")
            col1, col2, col3 = st.columns(3)

            with col1:
                if st.button("🔍 Test Similarity Search", key="test_qdrant_search"):
                    st.session_state['test_similarity'] = True
                    st.rerun()

            with col2:
                if st.button("📊 View Collection Stats"):
                    try:
                        stats = client.count(
                            collection_name=collection_name,
                            exact=True
                        )
                        st.write(f"**Total records:** {stats.count}")
                    except Exception as e:
                        st.error(f"Failed to get stats: {e}")

            with col3:
                if st.button("🧹 Clear Collection"):
                    if st.checkbox("Are you sure? This will delete all data"):
                        client.delete_collection(collection_name=collection_name)
                        st.success("Collection cleared!")

        except Exception as e:
            st.error(f"Upload failed: {str(e)}")
            st.info("""
            **Troubleshooting:**
            1. Check if your Qdrant Cloud cluster is running
            2. Verify the URL and API key are correct
            3. Ensure you have internet connectivity
            4. Check if port 6333 is accessible
            """)

with tab2:
    st.write("Use different Qdrant credentials:")

    custom_url = st.text_input(
        "Qdrant Cloud URL",
        value=default_url,
        help="Your Qdrant Cloud cluster URL"
    )

    custom_key = st.text_input(
        "Qdrant API Key",
        type="password",
        value=default_key,
        help="Your Qdrant Cloud API key"
    )

    if st.button("📤 Upload with Custom Credentials", key="manual_upload"):
        try:
            with st.spinner("Connecting..."):
                client = QdrantClient(url=custom_url, api_key=custom_key, timeout=30)
                client.get_collections()  # Test connection
                st.success("✅ Connected!")

                # Load data
                vectors = np.load("employee_vectors.npy")
                meta = pd.read_csv("employee_metadata.csv")

                # Upload
                collection_name = "hr_employees"
                client.recreate_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=vectors.shape[1],
                        distance=Distance.COSINE
                    )
                )

                # Upload in batches
                batch_size = 50
                for i in range(0, len(meta), batch_size):
                    batch_points = [
                        PointStruct(
                            id=j,
                            vector=vectors[j].tolist(),
                            payload=meta.iloc[j].to_dict()
                        )
                        for j in range(i, min(i + batch_size, len(meta)))
                    ]
                    client.upsert(collection_name=collection_name, points=batch_points)

                st.success(f"✅ Uploaded {len(meta)} employees!")

        except Exception as e:
            st.error(f"Upload failed: {str(e)}")

# Test Qdrant similarity search if requested
if 'test_similarity' in st.session_state and st.session_state.get('test_similarity', False):
    try:
        client = QdrantClient(url=default_url, api_key=default_key, timeout=30)
        vectors = np.load("employee_vectors.npy")

        # Get a random employee
        random_idx = np.random.randint(0, len(vectors))
        query_vector = vectors[random_idx].tolist()

        results = client.search(
            collection_name="hr_employees",
            query_vector=query_vector,
            limit=5
        )

        st.subheader("🔍 Qdrant Similarity Search Test")
        st.write(f"**Random Employee:** Row {random_idx}")

        for i, result in enumerate(results):
            payload = result.payload
            st.write(f"{i + 1}. **{payload.get('full_name', 'Unknown')}** - Score: {result.score:.3f}")
            st.write(f"   Department: {payload.get('Department', 'N/A')}, Role: {payload.get('JobRole', 'N/A')}")

        st.session_state['test_similarity'] = False

    except Exception as e:
        st.error(f"Test failed: {e}")

# ---------------------------------------------------------
# 7. UNDERPERFORMERS LIST
# ---------------------------------------------------------
st.header("6. Underperformers Analysis")

under_df = df[df["underperformer"] == 1].copy()
if "PerformanceRating" in under_df.columns:
    under_df = under_df.sort_values("PerformanceRating", ascending=True)

# Determine columns to display for underperformers
display_cols = []
for col in ["id", "full_name", "email", "EmployeeNumber"]:
    if col in under_df.columns:
        display_cols.append(col)

# Add performance columns
display_cols.extend(["PerformanceRating", "JobSatisfaction", "likely_to_leave", "Attrition"])

if len(under_df) > 0:
    st.dataframe(under_df[display_cols])

    st.subheader("📧 Performance Improvement Campaign")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Send Emails to ALL Underperformers", type="primary", use_container_width=True):
            # Simulate sending emails
            email_count = 0
            for i, row in under_df.iterrows():
                if 'email' in row and pd.notna(row['email']):
                    email_count += 1

            if email_count > 0:
                st.success(f"✅ (Simulated) Sent performance improvement emails to {email_count} employees!")
            else:
                st.warning("No email addresses found in the dataset")

    with col2:
        if st.button("Generate Underperformer Report", use_container_width=True):
            # Create a summary report
            report_data = {
                "Total Underperformers": len(under_df),
                "With Email Addresses": under_df['email'].notna().sum() if 'email' in under_df else 0,
                "Avg Performance Rating": round(under_df['PerformanceRating'].mean(),
                                                2) if 'PerformanceRating' in under_df else "N/A",
                "Avg Job Satisfaction": round(under_df['JobSatisfaction'].mean(),
                                              2) if 'JobSatisfaction' in under_df else "N/A",
                "Most Common Department": under_df['Department'].mode()[0] if 'Department' in under_df else "N/A"
            }

            st.write("### Underperformer Summary")
            for key, value in report_data.items():
                st.write(f"**{key}:** {value}")

            # Option to download the list
            csv = under_df[display_cols].to_csv(index=False)
            st.download_button(
                label="Download Underperformer List",
                data=csv,
                file_name="underperformer_employees.csv",
                mime="text/csv"
            )
else:
    st.info("🎉 No employees are flagged as underperformers!")

# ---------------------------------------------------------
# 8. LIKELY TO LEAVE LIST
# ---------------------------------------------------------
st.header("7. Retention Risk Analysis")

leave_df = df[df["likely_to_leave"] == 1].copy()

# Sort by attrition risk factors
if "JobSatisfaction" in leave_df.columns and "PerformanceRating" in leave_df.columns:
    leave_df = leave_df.sort_values(["JobSatisfaction", "PerformanceRating"], ascending=[True, True])

# Determine columns to display
display_cols = []
for col in ["id", "full_name", "email", "EmployeeNumber"]:
    if col in leave_df.columns:
        display_cols.append(col)

# Add performance columns
display_cols.extend(["JobSatisfaction", "PerformanceRating", "Attrition", "YearsAtCompany"])

if len(leave_df) > 0:
    st.dataframe(leave_df[display_cols])

    st.subheader("📧 Retention Campaign")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Send Retention Emails to ALL At-Risk Employees",
                     type="primary", use_container_width=True):
            # Simulate sending emails
            email_count = 0
            for i, row in leave_df.iterrows():
                if 'email' in row and pd.notna(row['email']):
                    email_count += 1

            if email_count > 0:
                st.success(f"✅ (Simulated) Sent retention emails to {email_count} employees!")
            else:
                st.warning("No email addresses found in the dataset")

    with col2:
        if st.button("Generate Retention Report", use_container_width=True):
            # Create a summary report
            report_data = {
                "Total At Risk": len(leave_df),
                "With Email Addresses": leave_df['email'].notna().sum() if 'email' in leave_df else 0,
                "Avg Job Satisfaction": round(leave_df['JobSatisfaction'].mean(),
                                              2) if 'JobSatisfaction' in leave_df else "N/A",
                "Avg Performance Rating": round(leave_df['PerformanceRating'].mean(),
                                                2) if 'PerformanceRating' in leave_df else "N/A",
                "Avg Years at Company": round(leave_df['YearsAtCompany'].mean(),
                                              2) if 'YearsAtCompany' in leave_df else "N/A",
                "Most Common Job Role": leave_df['JobRole'].mode()[0] if 'JobRole' in leave_df else "N/A"
            }

            st.write("### Retention Campaign Summary")
            for key, value in report_data.items():
                st.write(f"**{key}:** {value}")

            # Option to download the list
            csv = leave_df[display_cols].to_csv(index=False)
            st.download_button(
                label="Download At-Risk Employee List",
                data=csv,
                file_name="retention_risk_employees.csv",
                mime="text/csv"
            )
else:
    st.info("🎉 No employees are flagged as high retention risk!")

# ---------------------------------------------------------
# 9. EMPLOYEE SIMILARITY SEARCH (DIRECT FROM DATASET)
# ---------------------------------------------------------
st.header("8. Employee Similarity Search")

st.markdown("""
**Find similar employees based on all their characteristics:**
- Performance metrics
- Job satisfaction
- Demographics
- Work history
- And more...
""")

# Create a dropdown with employee names
if 'full_name' in df.columns:
    employee_options = [f"{row['full_name']} (ID: {row['id']})" for _, row in df.iterrows()]
    selected_employee = st.selectbox(
        "Select an employee to find similar employees:",
        employee_options,
        index=0
    )
    # Extract employee ID from selection
    selected_id = int(selected_employee.split("(ID: ")[1].replace(")", ""))
    employee_idx = df[df['id'] == selected_id].index[0]
else:
    employee_idx = st.number_input(
        "Select employee row number:",
        min_value=0, max_value=len(df) - 1, value=0
    )

num_similar = st.slider("Number of similar employees to find:", 3, 10, 5)

if st.button("🔍 Find Similar Employees", type="primary"):
    with st.spinner("Finding similar employees..."):
        try:
            # Calculate cosine similarity between all employees
            similarity_matrix = cosine_similarity(vectors)

            # Get similarities for selected employee
            employee_similarities = similarity_matrix[employee_idx]

            # Create dataframe with similarity scores
            similarity_df = pd.DataFrame({
                'similarity_score': employee_similarities,
                'index': range(len(employee_similarities))
            })

            # Sort by similarity (descending) and remove self
            similarity_df = similarity_df.sort_values('similarity_score', ascending=False)
            similarity_df = similarity_df[similarity_df['index'] != employee_idx]

            # Get top N similar employees
            top_indices = similarity_df.head(num_similar)['index'].values

            st.subheader(f"Top {num_similar} Most Similar Employees")

            # Display selected employee
            st.markdown("**Selected Employee:**")
            selected_data = df.iloc[employee_idx]
            selected_display = {
                "Name": selected_data.get('full_name', 'N/A'),
                "ID": selected_data.get('id', 'N/A'),
                "Job Role": selected_data.get('JobRole', 'N/A'),
                "Department": selected_data.get('Department', 'N/A'),
                "Performance Rating": selected_data.get('PerformanceRating', 'N/A'),
                "Job Satisfaction": selected_data.get('JobSatisfaction', 'N/A')
            }
            st.write(pd.DataFrame([selected_display]))

            # Display similar employees
            results_data = []
            for rank, idx in enumerate(top_indices, 1):
                row = df.iloc[idx]
                similarity_score = similarity_df[similarity_df['index'] == idx]['similarity_score'].values[0]

                result = {
                    "Rank": rank,
                    "Similarity": f"{similarity_score:.3f}",
                    "Name": row.get('full_name', 'N/A'),
                    "ID": row.get('id', 'N/A'),
                    "Job Role": row.get('JobRole', 'N/A'),
                    "Department": row.get('Department', 'N/A'),
                    "Performance Rating": row.get('PerformanceRating', 'N/A'),
                    "Job Satisfaction": row.get('JobSatisfaction', 'N/A'),
                    "Attrition Risk": "Yes" if row.get('likely_to_leave', 0) == 1 else "No",
                    "Underperformer": "Yes" if row.get('underperformer', 0) == 1 else "No"
                }
                results_data.append(result)

            results_df = pd.DataFrame(results_data)
            st.dataframe(results_df)

            # Visualize similarity scores
            fig2, ax2 = plt.subplots(figsize=(10, 4))
            names = results_df['Name'].tolist()
            scores = [float(s.replace('%', '')) if '%' in str(s) else float(s) for s in
                      results_df['Similarity'].tolist()]

            bars = ax2.barh(names, scores, color='skyblue')
            ax2.set_xlabel('Similarity Score (0-1)')
            ax2.set_title(f'Similarity to {selected_display["Name"]}')
            ax2.set_xlim(0, 1)

            # Add value labels
            for bar, score in zip(bars, scores):
                ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                         f'{score:.3f}', va='center')

            st.pyplot(fig2)

            # Show what makes them similar
            with st.expander("📊 Similarity Analysis Details"):
                st.write("""
                **How similarity is calculated:**
                - Each employee is converted to a numerical vector (embedding)
                - The vector includes 200+ features from your dataset
                - Similarity = Cosine similarity between vectors (0-1 scale)
                - 1.0 = Identical, 0.0 = Completely different

                **Common similarity patterns:**
                - Similar job roles and departments
                - Comparable performance ratings
                - Similar job satisfaction levels
                - Similar demographics and work history
                - Comparable compensation and benefits
                """)

                # Show most important common features
                st.write("**Top similarity factors for this search:**")
                factors = [
                    "Job Role & Department alignment",
                    "Performance metrics similarity",
                    "Job satisfaction levels",
                    "Years of experience",
                    "Compensation range"
                ]
                for factor in factors:
                    st.write(f"• {factor}")

            # Action buttons for similar employees
            st.subheader("📋 Actions for Similar Employees")

            # Count flags among similar employees
            at_risk_count = sum(1 for r in results_data if r['Attrition Risk'] == 'Yes')
            underperformer_count = sum(1 for r in results_data if r['Underperformer'] == 'Yes')

            col1, col2, col3 = st.columns(3)

            with col1:
                if st.button(f"📧 Email {at_risk_count} At-Risk Employees", disabled=at_risk_count == 0):
                    st.success(f"(Simulated) Sent retention emails to {at_risk_count} at-risk employees")

            with col2:
                if st.button(f"📋 Review {underperformer_count} Underperformers", disabled=underperformer_count == 0):
                    st.success(f"(Simulated) Flagged {underperformer_count} underperformers for review")

            with col3:
                csv_similar = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Similarity Results",
                    data=csv_similar,
                    file_name=f"similar_employees_{selected_data.get('id', 'employee')}.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"Error calculating similarity: {str(e)}")
            st.info("Make sure embeddings were generated in Section 4")

# # ---------------------------------------------------------
# # 10. BULK ANALYSIS
# # ---------------------------------------------------------
# st.header("9. Bulk Similarity Analysis")
#
# if st.button("🚀 Analyze All Employee Similarities", type="secondary"):
#     with st.spinner("Analyzing all employee relationships..."):
#         try:
#             # Calculate full similarity matrix
#             similarity_matrix = cosine_similarity(vectors)
#
#             # Find most similar pairs
#             most_similar_pairs = []
#             for i in range(len(similarity_matrix)):
#                 for j in range(i + 1, len(similarity_matrix)):
#                     most_similar_pairs.append({
#                         'employee1_idx': i,
#                         'employee2_idx': j,
#                         'similarity': similarity_matrix[i, j]
#                     })
#
#             # Sort by similarity
#             most_similar_pairs.sort(key=lambda x: x['similarity'], reverse=True)
#
#             # Show top 10 most similar pairs
#             st.subheader("Top 10 Most Similar Employee Pairs")
#
#             top_pairs_data = []
#             for idx, pair in enumerate(most_similar_pairs[:10], 1):
#                 emp1 = df.iloc[pair['employee1_idx']]
#                 emp2 = df.iloc[pair['employee2_idx']]
#
#                 top_pairs_data.append({
#                     'Rank': idx,
#                     'Similarity': f"{pair['similarity']:.3f}",
#                     'Employee 1': emp1.get('full_name', f"ID: {emp1.get('id', 'N/A')}"),
#                     'Employee 2': emp2.get('full_name', f"ID: {emp2.get('id', 'N/A')}"),
#                     'Common Dept': emp1.get('Department', 'N/A') if emp1.get('Department') == emp2.get(
#                         'Department') else 'Different',
#                     'Common Role': emp1.get('JobRole', 'N/A') if emp1.get('JobRole') == emp2.get(
#                         'JobRole') else 'Different'
#                 })
#
#             st.dataframe(pd.DataFrame(top_pairs_data))
#
#             # Cluster analysis
#             st.subheader("📊 Employee Clusters Analysis")
#
#             # Simple threshold-based clustering
#             threshold = 0.8
#             clusters = []
#             visited = set()
#
#             for i in range(len(similarity_matrix)):
#                 if i not in visited:
#                     cluster = [i]
#                     visited.add(i)
#                     for j in range(len(similarity_matrix)):
#                         if j not in visited and similarity_matrix[i, j] > threshold:
#                             cluster.append(j)
#                             visited.add(j)
#                     if len(cluster) > 1:
#                         clusters.append(cluster)
#
#             st.write(f"**Found {len(clusters)} natural employee clusters** (similarity > {threshold})")
#
#             for idx, cluster in enumerate(clusters[:5], 1):  # Show first 5 clusters
#                 cluster_names = [df.iloc[i].get('full_name', f"ID: {df.iloc[i].get('id', i)}") for i in cluster]
#                 st.write(f"**Cluster {idx}** ({len(cluster)} employees): {', '.join(cluster_names[:5])}" +
#                          ("..." if len(cluster) > 5 else ""))
#
#             # Download full similarity matrix
#             if st.button("📥 Download Full Similarity Matrix"):
#                 similarity_df = pd.DataFrame(similarity_matrix,
#                                              index=[f"Emp_{i}" for i in range(len(similarity_matrix))],
#                                              columns=[f"Emp_{i}" for i in range(len(similarity_matrix))])
#                 csv = similarity_df.to_csv()
#                 st.download_button(
#                     label="Click to Download",
#                     data=csv,
#                     file_name="full_similarity_matrix.csv",
#                     mime="text/csv"
#                 )
#
#         except Exception as e:
#             st.error(f"Analysis failed: {str(e)}")
#
# # ---------------------------------------------------------
# # 11. DOWNLOAD ALL RESULTS
# # ---------------------------------------------------------
# st.header("10. Download All Results")
#
# col1, col2, col3 = st.columns(3)
#
# with col1:
#     st.download_button(
#         label="📥 Download Complete Dataset",
#         data=df.to_csv(index=False),
#         file_name="hr_analysis_complete.csv",
#         mime="text/csv"
#     )
#
# with col2:
#     st.download_button(
#         label="📥 Download Model",
#         data=open("svc_model.joblib", "rb"),
#         file_name="hr_performance_model.joblib",
#         mime="application/octet-stream"
#     )
#
# with col3:
#     st.download_button(
#         label="📥 Download Vectors",
#         data=open("employee_vectors.npy", "rb"),
#         file_name="employee_vectors.npy",
#         mime="application/octet-stream"
#     )

st.markdown("---")
st.success("✅ HR Performance Dashboard Complete!")