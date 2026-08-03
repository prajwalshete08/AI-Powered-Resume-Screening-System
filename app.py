import streamlit as st
from services.pdf_parser import extract_pdf_text
from services.resume_extractor import clean_resume
from langchain_google_genai import ChatGoogleGenerativeAI

from chains.ats_chain import analyze_resume_chain
from chains.skill_chain import extract_skills_from_resume_chain
from chains.interview_chain import generate_question_chain
from chains.evaluation_chain import evaluate_answer_chain
from chains.rewrite_chain import rewrite_resume_chain
from chains.format_chain import format_resume_chain


from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableParallel
from langchain_openai import ChatOpenAI

import os
from dotenv import load_dotenv

load_dotenv()


SECTIONS = ["ATS Analysis", "Skills", "Interview", "Rewrite Resume"]

for key in ("resume_text", "ats", "skills", "source_file","current_question", 
        "latest_evaluation", "rewritten_resume", "html_resume"):
    st.session_state.setdefault(key, None)

for key in ("questions", "answers", "evaluations"):
    st.session_state.setdefault(key, [])

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.6,
    max_tokens=4096,
)

def run_analysis(cleaned_text: str, llm: ChatGroq):
    ats_chain = analyze_resume_chain(cleaned_text, llm)
    skill_chain = extract_skills_from_resume_chain(cleaned_text, llm)
    parallel_chain = RunnableParallel(ats=ats_chain, skills=skill_chain)
    result = parallel_chain.invoke({})
    st.session_state.ats = result["ats"]
    st.session_state.skills = result["skills"]

def render_ats(ats):
    st.subheader("ATS Analysis")
    st.metric(label="ATS Score", value=ats.ats_score)

    st.subheader("Strengths")
    for item in ats.strengths:
        st.write(f"- {item}")

    st.subheader("Weaknesses")
    for item in ats.weaknesses:  
        st.write(f"- {item}")

    st.subheader("Missing Keywords")
    for item in ats.missing_keywords:
        st.write(f"- {item}") 

    st.subheader("Improvements")
    for item in ats.improvements:
        st.write(f"- {item}")

    st.subheader("Summary")
    st.write(ats.summary)

# def render_skills(skills_result):
#     st.header("Skills Overview")

#     if skills_result.candidate_name:
#         st.markdown(f"**Candidate:** {skills_result.candidate_name}")
#     if skills_result.target_role:
#         st.markdown(f"**Target Role:** {skills_result.target_role}")

#     st.subheader("Profile Summary")
#     st.write(skills_result.extraction_summary)

#     st.subheader("Skills by Category")
#     skill_groups = {
#         "Programming Languages": skills_result.skills.programming_languages,
#         "Frameworks & Libraries": skills_result.skills.frameworks_and_libraries,
#         "Databases": skills_result.skills.databases,
#         "Cloud & DevOps": skills_result.skills.cloud_and_devops,
#         "Tools & Platforms": skills_result.skills.tools_and_platforms,
#         "AI & ML": skills_result.skills.ai_and_ml,
#         "Domains & Concepts": skills_result.skills.domains_and_concepts,
#         "APIs & Protocols": skills_result.skills.apis_and_protocols,
#     }
#     for group_name, items in skill_groups.items():
#         if not items:
#             continue
#         with st.expander(f"{group_name} ({len(items)})"):
#             for skill in items:
#                 st.markdown(
#                     f"- **{skill.name}** — "
#                     f"`{skill.confidence.value}` · `{skill.proficiency_signal.value}`  \n"
#                     f"  _{skill.evidence}_"
#                 )

#     if skills_result.interview_focus_areas:
#         st.subheader("Interview Focus Areas")
#         for focus in skills_result.interview_focus_areas:
#             st.markdown(
#                 f"🎯 **{focus.skill}** (`{focus.suggested_depth.value}`)  \n"
#                 f"{focus.reason}"
#             )

#     if skills_result.skills_flat_list:
#         st.subheader("All Skills")
#         st.markdown(" ".join(f"`{s}`" for s in skills_result.skills_flat_list))

def render_skills(skills_result):
    st.title("🧠 Resume Skills Analysis")

    # ---------------- Candidate Details ----------------
    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Candidate",
            skills_result.candidate_name if skills_result.candidate_name else "Not Found"
        )

    with col2:
        st.metric(
            "Target Role",
            skills_result.target_role if skills_result.target_role else "Not Inferred"
        )

    st.divider()

    # ---------------- Summary ----------------
    st.subheader("📄 Profile Summary")
    st.info(skills_result.extraction_summary)

    st.divider()

    # ---------------- Skills ----------------
    st.subheader("🛠 Skills by Category")

    skill_groups = {
        "💻 Programming Languages": skills_result.skills.programming_languages,
        "⚙️ Frameworks & Libraries": skills_result.skills.frameworks_and_libraries,
        "🗄 Databases": skills_result.skills.databases,
        "☁️ Cloud & DevOps": skills_result.skills.cloud_and_devops,
        "🔧 Tools & Platforms": skills_result.skills.tools_and_platforms,
        "🤖 AI & Machine Learning": skills_result.skills.ai_and_ml,
        "📚 Domains & Concepts": skills_result.skills.domains_and_concepts,
        "🌐 APIs & Protocols": skills_result.skills.apis_and_protocols,
    }

    for category, skills in skill_groups.items():

        if not skills:
            continue

        with st.expander(f"{category} ({len(skills)})", expanded=False):

            cols = st.columns(3)

            for i, skill in enumerate(skills):
                cols[i % 3].success(skill.name)

    st.divider()

    # ---------------- Interview Focus ----------------
    if skills_result.interview_focus_areas:

        st.subheader("🎯 Interview Focus Areas")

        for idx, focus in enumerate(skills_result.interview_focus_areas, start=1):

            with st.container(border=True):

                st.markdown(f"### {idx}. {focus.skill}")
                st.write(focus.reason)

    st.divider()

    # ---------------- All Skills ----------------
    if skills_result.skills_flat_list:

        st.subheader("📌 All Extracted Skills")

        skills_text = " ".join(
            [f"`{skill}`" for skill in skills_result.skills_flat_list]
        )

        st.markdown(skills_text)

def render_result(evaluation):
    st.divider()
    st.subheader("Evaluation")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Overall", f"{evaluation.overall_score}/10")

    with col2:
        st.metric( "Technical", f"{evaluation.technical_accuracy}/10")

    with col3:
        st.metric("Clarity", f"{evaluation.clarity}/10")

    st.write("### Strengths")
    for item in evaluation.strengths:
        st.write(f"✅ {item}")

    st.write("### Weaknesses")
    for item in evaluation.weaknesses:
        st.write(f"❌ {item}")

    st.write("### Improvements")
    for item in evaluation.improvements:
        st.write(f"💡 {item}")

    st.write("### Ideal Answer")
    st.info(evaluation.ideal_answer)

def render_progress_metrics():
    completed = len(st.session_state.answers)
    avg_score = (st.session_state.total_score / completed if completed > 0 else 0)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Questions Completed", completed)

    with col2:
        st.metric("Average Score", round(avg_score, 1))

    with col3:
        st.metric("Total Score",st.session_state.total_score)

    progress = min(completed / 10, 1.0)
    st.progress(progress)

def render_questions_history():
    with st.expander("Interview History"):
        for i, (q, a, e) in enumerate(
            zip(
                st.session_state.questions,
                st.session_state.answers,
                st.session_state.evaluations
            )
        ):
            st.write(f"### Question {i+1}")
            st.write(q.question)
            st.write("**Your Answer:**")
            st.write(a)
            st.write(f"Score: {e.overall_score}/10")

            st.divider()


def render_questions():
    st.header("Mock Interview")
    #render_progress_metrics()
    st.divider()

    if st.button("Start Mock Interview"):
        st.session_state.questions = []
        st.session_state.answers = []
        st.session_state.evaluations = []
        st.session_state.total_score = 0

        question = generate_question_chain(name=st.session_state.skills.candidate_name,
                role=st.session_state.skills.target_role,
                skills=st.session_state.skills.skills_flat_list,
                previous_questions=[],
                llm=llm).invoke({})
        st.session_state.current_question = question
        st.session_state.questions.append(question)

    if st.session_state.current_question:
        question = st.session_state.current_question
        st.subheader(f"Question ({question.difficulty})")
        st.info(question.question)

        answer = st.text_area("Your Answer")
        if st.button("Submit Answer"):
            evaluation = evaluate_answer_chain(question=st.session_state.current_question,
                answer=answer,
                difficulty=st.session_state.current_question.difficulty,
                llm=llm
            ).invoke({})

            st.session_state.answers.append(answer)
            st.session_state.evaluations.append(evaluation)
            st.session_state.total_score += evaluation.overall_score

            next_question = generate_question_chain(
                name=st.session_state.skills.candidate_name,
                role=st.session_state.skills.target_role,
                skills=st.session_state.skills.skills_flat_list,
                previous_questions=st.session_state.questions,
                llm=llm
            ).invoke({})
            st.session_state.current_question = next_question
            st.session_state.questions.append(next_question)
            st.session_state.latest_evaluation = evaluation

    st.rerun()

    if ("latest_evaluation" in st.session_state and st.session_state.latest_evaluation):
        render_result(st.session_state.latest_evaluation)

def render_rewrite_resume():
    job_role = st.text_input("Enter Job Role")
    job_description = st.text_area("Enter Job Description")

    if st.button("Rewrite Resume"):
        if job_role and job_description:
            rewritten_resume = rewrite_resume_chain(
                resume=st.session_state.resume_text,
                ats=st.session_state.ats,
                skills=st.session_state.skills.skills_flat_list,
                job_role=job_role,
                job_description=job_description,
                llm=llm
            ).invoke({})
            st.session_state.rewritten_resume = rewritten_resume  # ← fix key name too
            st.session_state.html_resume = None                   # reset on new rewrite
        else:
            st.warning("Please fill in both fields.")

    if st.session_state.get("rewritten_resume"):
        st.markdown(st.session_state.rewritten_resume)

        if st.button("Format Resume"):
            html_resume = format_resume_chain(st.session_state.rewritten_resume)
            st.session_state.html_resume = html_resume

    if st.session_state.get("html_resume"):
        st.components.v1.html(st.session_state.html_resume, height=1100, scrolling=True)
        st.download_button(
            label="⬇️ Download Resume (.html)",
            data=st.session_state.html_resume,
            file_name=f"{st.session_state.rewritten_resume.contact.name.replace(' ', '_')}_resume.html",
            mime="text/html",
        )


def main():
    st.set_page_config(page_title="My Streamlit App", page_icon=":smiley:", layout="wide")

    with st.sidebar:
        st.title("AI Resume Analyzer")
        uploaded_file = st.file_uploader("Upload your resume (PDF format)", type=["pdf"])
        if uploaded_file:
            with st.spinner("Extracting text from PDF..."):
                raw_text = extract_pdf_text(uploaded_file)
                cleaned_text = clean_resume(raw_text)
                if not cleaned_text.strip():
                    st.error("The uploaded PDF does not contain any extractable text.")
                st.toast("PDF uploaded successfully!")

            st.session_state.source_file = uploaded_file.name
            st.session_state.resume_text = cleaned_text
            with st.spinner("Analyzing resume..."):
                run_analysis(cleaned_text,llm)
            st.success("Resume analysis completed!")

        section = st.sidebar.radio("Section", SECTIONS,disabled=st.session_state is None)  

    if st.session_state.ats is None:
        st.title("AI Resume ATS Analyzer")
        st.info("Upload a PDF resume from the sidebar to get started.")
        return   

    if section == "ATS Analysis":
        render_ats(st.session_state.ats)
    elif section == "Skills":
        render_skills(st.session_state.skills)
    elif section == "Interview":
        render_questions()
    elif section == "Rewrite Resume":
        render_rewrite_resume()   




if __name__ == "__main__":
  main()