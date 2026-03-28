import os
from pathlib import Path
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

KB_DIR = Path(__file__).parent.parent / "knowledge_base"
FAISS_INDEX_PATH = Path(__file__).parent.parent / "data" / "faiss_index"

MEDICAL_KNOWLEDGE = """
Diabetes Mellitus: A Comprehensive Overview

Type 1 Diabetes:
Type 1 diabetes is an autoimmune condition where the immune system attacks and destroys the insulin-producing beta cells in the pancreas. It accounts for about 5-10% of all diabetes cases. Patients require lifelong insulin therapy. Common symptoms include excessive thirst, frequent urination, unexplained weight loss, fatigue, and blurred vision. It typically develops in children and young adults. The exact cause involves both genetic and environmental factors. HLA genes play a significant role in susceptibility. Management includes multiple daily insulin injections or continuous subcutaneous insulin infusion (insulin pump). Blood glucose monitoring is essential multiple times daily. Carbohydrate counting helps with insulin dosing.

Type 2 Diabetes:
Type 2 diabetes is the most common form, accounting for 90-95% of cases. It occurs when the body doesn't use insulin properly (insulin resistance) and eventually doesn't produce enough insulin. Key risk factors include obesity (especially abdominal obesity), physical inactivity, family history, age over 45, and prediabetes. The Pima Indians population has one of the highest rates of type 2 diabetes in the world, likely due to a combination of genetic factors and lifestyle changes. Initial treatment focuses on lifestyle modifications; medications are added progressively. The disease progresses over time requiring more intensive therapy.

Risk Factors for Diabetes:
Major risk factors include: Body Mass Index (BMI) over 25, particularly over 30 (obese); Waist circumference greater than 40 inches in men or 35 inches in women; Physical inactivity (less than 150 minutes of moderate activity per week); Family history of diabetes in first-degree relatives; Age 45 years or older; History of gestational diabetes; Polycystic ovary syndrome; High blood pressure (above 140/90 mmHg); Abnormal cholesterol levels (HDL below 35 mg/dL or triglycerides above 250 mg/dL); History of cardiovascular disease; Certain ethnic groups including African Americans, Hispanic/Latino Americans, American Indians, and Asian Americans.

Diagnostic Criteria:
Fasting plasma glucose test: Normal below 100 mg/dL, Prediabetes 100-125 mg/dL, Diabetes 126 mg/dL or higher. Must be confirmed by repeat testing on a separate day.
Oral glucose tolerance test (2-hour): Normal below 140 mg/dL, Prediabetes 140-199 mg/dL, Diabetes 200 mg/dL or higher.
HbA1c (glycated hemoglobin): Normal below 5.7%, Prediabetes 5.7-6.4%, Diabetes 6.5% or higher. Reflects average blood glucose over past 2-3 months.
Random blood glucose: Diabetes 200 mg/dL or higher with symptoms of hyperglycemia.

Symptoms of Diabetes:
Classic symptoms of hyperglycemia include polyuria (frequent urination), polydipsia (excessive thirst), and polyphagia (increased hunger). Other symptoms: unexplained weight loss, fatigue, blurred vision, slow-healing sores, frequent infections, tingling or numbness in hands or feet. Type 1 often presents acutely; type 2 may be asymptomatic for years.

Glucose and Blood Sugar Management:
Normal fasting blood glucose is 70-100 mg/dL. Postprandial (after meal) glucose should be below 140 mg/dL at 2 hours. In diabetes management, target fasting glucose is typically 80-130 mg/dL and post-meal glucose below 180 mg/dL. Continuous glucose monitoring (CGM) helps track glucose patterns throughout the day and night. Hypoglycemia (low blood sugar) occurs when glucose falls below 70 mg/dL, causing shakiness, confusion, and in severe cases, unconsciousness. Hyperglycemia over time causes organ damage.

Insulin and Pancreatic Function:
Insulin is produced by beta cells in the islets of Langerhans in the pancreas. It facilitates glucose uptake by cells, especially muscle and fat cells, by binding to insulin receptors. In type 2 diabetes, insulin resistance means cells don't respond properly to insulin signals. The pancreas compensates by producing more insulin, but eventually beta cell function declines. Normal fasting insulin levels are 2-25 mIU/L. C-peptide levels reflect endogenous insulin production and help distinguish type 1 from type 2 diabetes.

BMI and Obesity:
BMI is calculated as weight(kg)/height(m)^2. Classifications: Underweight below 18.5, Normal 18.5-24.9, Overweight 25-29.9, Obese Class I 30-34.9, Obese Class II 35-39.9, Obese Class III 40+. Obesity is strongly associated with type 2 diabetes and cardiovascular disease. Visceral fat (abdominal) is particularly dangerous as it releases inflammatory cytokines and free fatty acids. Weight loss of 5-10% body weight significantly reduces diabetes risk and improves glycemic control in established diabetes.

Complications of Diabetes:
Microvascular complications: Diabetic retinopathy (leading cause of new blindness in working-age adults), nephropathy (kidney disease, leading cause of end-stage renal disease), neuropathy (nerve damage causing pain, numbness, autonomic dysfunction). Macrovascular complications: Cardiovascular disease (2-4x increased risk compared to non-diabetics), stroke, peripheral artery disease. Other: Diabetic foot ulcers (leading cause of non-traumatic lower limb amputation), increased infection susceptibility, cognitive decline, depression, sexual dysfunction, sleep apnea. Regular monitoring every 3 months (HbA1c, blood pressure, weight) and annually (dilated eye exam, urine albumin, kidney function, lipids, comprehensive foot exam) is essential.

Treatment Approaches:
Lifestyle modifications: Mediterranean or DASH diet rich in vegetables, whole grains, lean proteins and healthy fats; 150+ minutes moderate or 75 minutes vigorous exercise weekly; weight management; smoking cessation; alcohol moderation. Medications for type 2: Metformin (first-line, reduces hepatic glucose production), SGLT-2 inhibitors (also protect heart and kidneys, cause glycosuria), GLP-1 receptor agonists (also cause weight loss and cardiovascular protection), DPP-4 inhibitors (weight neutral), sulfonylureas (increase insulin secretion, risk of hypoglycemia), thiazolidinediones (improve insulin sensitivity), insulin therapy (various types: rapid, short, intermediate, long-acting). Surgery: Bariatric surgery (gastric bypass, sleeve gastrectomy) can achieve diabetes remission in severely obese patients.

Prevention of Type 2 Diabetes:
The Diabetes Prevention Program (DPP) showed that lifestyle intervention reducing weight by 7% and increasing physical activity to 150 min/week reduced diabetes incidence by 58% in high-risk individuals. Metformin reduced risk by 31%. Structured programs targeting diet, exercise, and behavioral changes are highly effective. Screening high-risk individuals enables early intervention before full diabetes develops.

Diabetes Pedigree Function:
The Diabetes Pedigree Function (DPF) is a measure that scores the likelihood of diabetes based on family history. It provides a synthesis of the diabetes mellitus history in relatives and the genetic relationship of those relatives to the subject. Higher values indicate greater genetic risk. It was developed by Smith et al. and ranges approximately from 0.08 to 2.42 in the Pima dataset. A DPF above 0.5 suggests moderate family history risk; above 1.0 indicates strong genetic predisposition.

Skin Thickness and Insulin Resistance:
Triceps skinfold thickness correlates with body fat and insulin resistance. Higher skin thickness (especially above 20mm for women) indicates more subcutaneous fat and higher diabetes risk. Combined with BMI, it provides a better picture of fat distribution and metabolic risk. Normal triceps skinfold: 10-20mm in women, 8-15mm in men.

Blood Pressure and Diabetes:
Hypertension (high blood pressure) affects approximately 70% of adults with diabetes. The combination significantly increases cardiovascular risk. Target blood pressure for diabetics is below 130/80 mmHg. ACE inhibitors and ARBs are preferred medications as they also protect kidneys from diabetic nephropathy. Uncontrolled hypertension accelerates all diabetic complications. Lifestyle measures: DASH diet, reduced sodium intake, weight loss, regular exercise, moderation of alcohol.

Pregnancy and Gestational Diabetes:
Gestational diabetes affects 2-10% of pregnancies. Women who had gestational diabetes have a 35-60% chance of developing type 2 diabetes within 10-20 years. The Pima dataset includes 'Pregnancies' as a feature because multiple pregnancies increase exposure to gestational hormones that can promote insulin resistance. Screening for gestational diabetes typically occurs at 24-28 weeks of pregnancy. Treatment involves diet modification, blood glucose monitoring, and insulin if needed. Risks to baby include macrosomia, hypoglycemia after birth, and increased future obesity/diabetes risk.
"""


def load_documents() -> List[Document]:
    documents = []

    # Try to load PDFs
    KB_DIR.mkdir(exist_ok=True)
    pdf_files = list(KB_DIR.glob("*.pdf"))

    if pdf_files:
        for pdf_path in pdf_files:
            try:
                loader = PyPDFLoader(str(pdf_path))
                docs = loader.load()
                documents.extend(docs)
                print(f"Loaded PDF: {pdf_path.name}")
            except Exception as e:
                print(f"Error loading {pdf_path}: {e}")

    # Always add built-in knowledge
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    knowledge_docs = splitter.create_documents([MEDICAL_KNOWLEDGE])
    for doc in knowledge_docs:
        doc.metadata = {'source': 'built-in medical knowledge', 'type': 'medical reference'}
    documents.extend(knowledge_docs)

    return documents


def get_or_create_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if FAISS_INDEX_PATH.exists():
        try:
            vectorstore = FAISS.load_local(
                str(FAISS_INDEX_PATH), embeddings, allow_dangerous_deserialization=True
            )
            return vectorstore
        except Exception:
            pass

    documents = load_documents()
    vectorstore = FAISS.from_documents(documents, embeddings)
    FAISS_INDEX_PATH.parent.mkdir(exist_ok=True)
    vectorstore.save_local(str(FAISS_INDEX_PATH))
    return vectorstore


_vectorstore = None


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = get_or_create_vectorstore()
    return _vectorstore


def run_rag_agent(query: str) -> dict:
    api_key = os.getenv("MISTRAL_API_KEY", "")

    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    if api_key:
        llm = ChatMistralAI(api_key=api_key, model="mistral-small-latest", temperature=0)
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )
        result = qa_chain.invoke({"query": query})
        answer = result.get('result', 'No answer found')
        source_docs = result.get('source_documents', [])
    else:
        # Fallback: just retrieve relevant docs
        docs = retriever.invoke(query)
        answer = "No Mistral API key configured. Retrieved relevant passages:\n\n"
        answer += "\n\n---\n\n".join([doc.page_content for doc in docs[:2]])
        source_docs = docs

    return {
        'answer': answer,
        'source_documents': source_docs,
        'query': query,
        'num_sources': len(source_docs)
    }


if __name__ == "__main__":
    result = run_rag_agent("What are the main risk factors for type 2 diabetes?")
    print(result['answer'])
