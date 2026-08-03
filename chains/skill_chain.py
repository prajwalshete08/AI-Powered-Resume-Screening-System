from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from prompts.prompt_reader import get_skills_prompt


# -----------------------------

class Skill(BaseModel):
    name: str = Field(..., description="Skill or technology name")


class Skills(BaseModel):
    programming_languages: List[Skill] = Field(default_factory=list)
    frameworks_and_libraries: List[Skill] = Field(default_factory=list)
    databases: List[Skill] = Field(default_factory=list)
    cloud_and_devops: List[Skill] = Field(default_factory=list)
    tools_and_platforms: List[Skill] = Field(default_factory=list)
    ai_and_ml: List[Skill] = Field(default_factory=list)
    domains_and_concepts: List[Skill] = Field(default_factory=list)
    apis_and_protocols: List[Skill] = Field(default_factory=list)


class InterviewFocusArea(BaseModel):
    skill: str
    reason: str


class ResumeSkillExtractionResponse(BaseModel):
    candidate_name: Optional[str] = None
    target_role: Optional[str] = None

    extraction_summary: str

    skills: Skills

    interview_focus_areas: List[InterviewFocusArea] = Field(default_factory=list)

    skills_flat_list: List[str] = Field(default_factory=list)

def create_context(resume):
    return f"""
    System Prompt : {get_skills_prompt()}
    Resume : {resume}
    """

def extract_skills_from_resume_chain(resume_text: str, llm):
    context = create_context(resume_text)
    prompt = ChatPromptTemplate.from_messages([("human", context)])
    structured_llm = llm.with_structured_output(ResumeSkillExtractionResponse)
    chain = prompt | structured_llm

    return chain