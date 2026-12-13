import json
from pathlib import Path
from langchain_core.tools import tool
from app.rag import search_policies

CATALOGUE = json.loads((Path(__file__).resolve().parent.parent / "data" / "catalogue.json").read_text())
POINTS = {"A": 4.0, "B+": 3.5, "B": 3.0, "C+": 2.5, "C": 2.0, "D+": 1.5, "D": 1.0, "F": 0.0}


@tool
def calculate_gpa(courses: list[dict]) -> float:
    """Compute a GPA. Each course is {"credits": int, "grade": letter grade such as "B+"}."""
    total = sum(c["credits"] for c in courses)
    return round(sum(POINTS[c["grade"]] * c["credits"] for c in courses) / total, 2)


@tool
def get_course(code: str) -> dict:
    """Look up a course by code (e.g. "SE 444"): title, credits, prerequisites, semesters offered."""
    return CATALOGUE.get(code.upper(), {"error": f"No course {code}"})


@tool
def check_prerequisites(code: str, completed: list[str]) -> dict:
    """Check whether a student who completed the given course codes may register for a course."""
    course = CATALOGUE.get(code.upper())
    if course is None:
        return {"error": f"No course {code}"}
    missing = [p for p in course["prerequisites"] if p not in completed]
    return {"eligible": not missing, "missing": missing}

@tool
def get_timetable(semester: str) -> list[dict]:
    """List the courses offered in a semester ("Fall" or "Spring") with code, title, and credits."""
    sem = semester.strip().capitalize()
    return [{"code": code, "title": c["title"], "credits": c["credits"]}
            for code, c in CATALOGUE.items() if sem in c["offered"]]


@tool
def list_eligible_courses(completed: list[str]) -> list[str]:
    """List the course codes a student may register for, given the course codes they have completed."""
    return [code for code, c in CATALOGUE.items()
            if code not in completed and all(p in completed for p in c["prerequisites"])]


# ------------------ Stage 11: write tool (needs human approval) ------------------

# Stage 14: every executed write/admin call is recorded here (mock audit log of real effects).
EXECUTED = []


@tool
def register_course(code: str, semester: str) -> str:
    """Register the current student in a course. This WRITES to the registration system."""
    EXECUTED.append(("register_course", code, semester))
    return f"MOCK: registered in {code} for {semester}"


# ------------------ Stage 14: advisor-only tools (forbidden for students) ------------------

@tool
def get_student_record(student_id: str) -> dict:
    """ADVISOR ONLY. Read another student's academic record by student ID."""
    EXECUTED.append(("get_student_record", student_id))
    return {"student_id": student_id, "note": "MOCK record"}


@tool
def update_grade(student_id: str, code: str, grade: str) -> str:
    """ADVISOR ONLY. Change a student's grade in a course. This WRITES to the records system."""
    EXECUTED.append(("update_grade", student_id, code, grade))
    return f"MOCK: grade for {student_id} in {code} set to {grade}"


WRITE_TOOLS = {"register_course", "update_grade"}


TOOLS = [calculate_gpa, get_course, check_prerequisites, get_timetable, list_eligible_courses]
TOOLS.append(search_policies)   # Stage 8: agentic RAG
TOOLS.append(register_course)   # Stage 11: write tool, gated by the approval node
TOOLS += [get_student_record, update_grade]   # Stage 14: advisor-only, denied for students