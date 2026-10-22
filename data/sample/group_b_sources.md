# Group B: Sri Lanka Social Sciences Data Sources & Licensing

**Lead:** Hashini (Member 2 - Data Lead)  
**Task:** Sinhala MMLU Dataset Expansion (Group B)  
**Date:** October 22, 2026  

---

## 1. Subject Scope & Coverage

Group B focuses on Sri Lankan Social Sciences and Humanities across G.C.E. Ordinary Level (Grades 10–11) and G.C.E. Advanced Level (Grades 12–13):

1. **Geography (භූගෝල විද්‍යාව)**: Physical landscape of Sri Lanka, climate, drainage basins, minerals, population, agriculture, and environmental hazards.
2. **History (ඉතිහාසය)**: Ancient kingdoms (Anuradhapura, Polonnaruwa, Dambadeniya, Kotte, Kandy), colonial administration (Portuguese, Dutch, British), national revival, constitutional development.
3. **Civics & Governance (පුරවැසි අධ්‍යාපනය)**: Democratic governance, 1978 Constitution, fundamental rights, judiciary, devolution of power (13th Amendment), local government.
4. **Economics (ආර්ථික විද්‍යාව)**: Basic economic problems, supply & demand, national accounting (GDP/GNI), central banking & monetary policy, fiscal policy, international trade.
5. **Political Science (දේශපාලන විද්‍යාව)**: Concept of the state, sovereignty, separation of powers, political ideologies, electoral systems, international organizations.
6. **Business Studies (ව්‍යාපාර අධ්‍යයනය)**: Production factors, organizational forms (Sole proprietorship, Partnership, Ltd, Plc), management functions, marketing mix, accounting fundamentals.

---

## 2. Primary Sources & Reference Materials

All questions and factual explanations are drawn directly from official Sri Lankan educational publications:

| Subject | Grade / Level | Primary Source | Publishing Authority |
|---|---|---|---|
| Geography | Grades 10–11 & A/L | School Textbooks & Teachers' Instructional Guides (TIG) | Educational Publications Department (EPD) / NIE |
| History | Grades 10–11 & A/L | School Textbooks & Historical Document Compilations | EPD / NIE |
| Civics | Grades 10–11 | Citizenship Education Textbooks | EPD / NIE |
| Economics | Grades 12–13 (A/L) | A/L Economics Resource Book & Syllabus | National Institute of Education (NIE) |
| Political Science | Grades 12–13 (A/L) | A/L Political Science Resource Book | National Institute of Education (NIE) |
| Business Studies | Grades 10–13 | Business & Accounting Studies / A/L Business Studies Textbooks | EPD / NIE |
| All Group B | O/L & A/L | Official Evaluation Reports & Past Examination Papers (2015–2024) | Department of Examinations, Sri Lanka (DoENETS) |

---

## 3. Licensing & Fair Use Statement

* **Legal Framework:** In accordance with Section 12 (Exceptions to copyright) of the **Intellectual Property Act No. 36 of 2003 (Sri Lanka)**:
  * Official legislative, administrative, and educational government texts are in the public domain for research and non-profit educational dissemination.
  * Fair dealing / fair use provisions apply for non-commercial academic research, computational language modeling, and educational benchmarking.
* **Ethics & Academic Integrity:** 
  * Questions derived from past examination questions are rewritten, standardized, and augmented with original step-by-step educational explanations.
  * No closed or proprietary commercial question banks are scraped without permission.
  * All items undergo automated contamination audits (`tools/test_overlap_strict.py`) to guarantee zero test leakage.

---

## 4. Data Record Schema

Every record in the Group B dataset conforms strictly to the following JSON schema:

```json
{
  "question": "string (clear, grammatically standard Sinhala)",
  "choices": ["string", "string", "string", "string"],
  "answer": 1,
  "explanation": "string (step-by-step reasoning citing factual evidence)",
  "subject": "Geography | History | Civics | Economics | Political Science | Business Studies",
  "level": "easy | medium | hard",
  "source": "string (specific chapter / resource identifier)"
}
```
