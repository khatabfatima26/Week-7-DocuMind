"""Writes eval/qa.jsonl: the hand-written evaluation set.
Every answerable question has a reference answer and the gold document + page(s)
(PDF page numbers, 1-based), checked by reading the PDFs."""
import json
from pathlib import Path

A = "answerable"; O = "out_of_scope"; U = "urdu"
rows = [
 # ---- Display screen equipment (indg36) ----
 (A, "Which workers count as DSE users under the Display Screen Equipment Regulations?",
  "Workers who use display screen equipment as a significant part of their normal work, daily, for continuous periods of an hour or more.", [("indg36", 1)]),
 (A, "If an eye test shows a DSE user needs glasses only for screen work, what does the employer have to pay for?",
  "The employer must pay for a basic pair of frames and lenses; it does not have to pay for expensive frames or lenses.", [("indg36", 4), ("indg36", 5)]),
 (A, "Does the law set how long and how often breaks from screen work must be?",
  "No. The timing and length of breaks for DSE work is not set down in law; short, frequent breaks are better than longer, infrequent ones.", [("indg36", 3)]),
 (A, "When does a DSE workstation assessment need to be reviewed?",
  "When major changes are made to equipment, furniture, work environment or software; when users change workstations; when the work tasks change considerably; or when the controls may be causing other problems.", [("indg36", 5)]),
 (A, "How high should a computer screen be compared with the user's eyes?",
  "The user's eyes should be at the same height as the top of the screen, with forearms approximately horizontal.", [("indg36", 2)]),
 # ---- First aid (indg214) ----
 (A, "What is the minimum first-aid provision on any work site?",
  "A suitably stocked first-aid kit, an appointed person to take charge of first-aid arrangements, and information for employees about the first-aid arrangements.", [("indg214", 1)]),
 (A, "How many sterile plasters are suggested for a first-aid box in a low-hazard workplace?",
  "20 individually wrapped sterile plasters of assorted sizes.", [("indg214", 2)]),
 (A, "Does an appointed person need first-aid training?",
  "No. An appointed person does not need first-aid training; they look after first-aid equipment and facilities and call the emergency services.", [("indg214", 2)]),
 (A, "An office has 60 employees. What first-aid personnel does HSE suggest?",
  "For a low-hazard workplace with more than 50 employees: at least one first-aider trained in first aid at work (FAW) for every 100 employed (or part thereof).", [("indg214", 7)]),
 (A, "Do employers have to provide first aid for members of the public who visit?",
  "There is no legal duty to provide first aid for non-employees, but HSE strongly recommends including them in first-aid provision.", [("indg214", 6)]),
 # ---- RIDDOR (indg453) ----
 (A, "How long must a worker be off work after an accident before it has to be reported under RIDDOR?",
  "More than seven consecutive days, not counting the day of the accident.", [("indg453", 2), ("indg453", 4)]),
 (A, "Which fractures are not specified injuries under RIDDOR?",
  "Fractures to fingers, thumbs and toes are excluded from the specified injuries.", [("indg453", 2)]),
 (A, "Are suicides reportable under RIDDOR?",
  "No. Suicides are not reportable because the death does not result from a work-related accident.", [("indg453", 2)]),
 (A, "What telephone number can be used to report fatal and specified injuries?",
  "The Incident Contact Centre on 0845 300 9923, Monday to Friday 8.30 am to 5 pm.", [("indg453", 4)]),
 (A, "Which injuries must be recorded even if they do not need to be reported?",
  "Occupational accidents that leave a worker away from work or incapacitated for more than three consecutive days (not counting the day of the accident).", [("indg453", 4)]),
 # ---- Workplace health, safety and welfare (indg244) ----
 (A, "What is the minimum temperature for an office?",
  "At least 16 °C for mainly sedentary work such as offices; at least 13 °C if the work involves physical effort.", [("indg244", 2)]),
 (A, "How much space per person should a workroom have?",
  "At least 11 cubic metres per person (room volume divided by the number of people), counting any part over 3.0 m high as 3.0 m.", [("indg244", 3)]),
 (A, "How high should the upper rail be on the open side of a staircase?",
  "At 900 mm or higher, with a lower rail as well.", [("indg244", 5)]),
 (A, "How often should drinking water containers be refilled?",
  "At least daily, unless they are chilled water dispensers whose containers are returned to the supplier for refilling.", [("indg244", 6)]),
 # ---- Welfare at work (indg293) ----
 (A, "How many toilets and washbasins are needed for 30 people of mixed sex?",
  "Three toilets and three washbasins (the 26-50 band in the mixed-use table).", [("indg293", 2)]),
 (A, "Can employees at a temporary worksite just use public toilets?",
  "Only as a last resort; public toilets should not be used just because they are cheaper when better facilities are reasonably practicable.", [("indg293", 2)]),
 (A, "Does an employer have to provide a smoking room?",
  "No. It is against the law to smoke in virtually all enclosed public places and workplaces in England, including most work vehicles.", [("indg293", 3), ("indg244", 7)]),
 # ---- Manual handling (indg143) ----
 (A, "What does manual handling mean?",
  "Transporting or supporting a load by hand or bodily force, including lifting, lowering, pushing, pulling, moving or carrying.", [("indg143", 2)]),
 (A, "What are the filter weights for handling while seated?",
  "Men 5 kg and women 3 kg, for two-handed lifting with the hands in the green zone.", [("indg143", 10)]),
 (A, "How often can lifting happen before a more detailed manual handling assessment is needed?",
  "A more detailed assessment is needed if the handling is more frequent than one lift every two minutes.", [("indg143", 8)]),
 (A, "How far can a load be carried under the carrying risk filter?",
  "No further than about 10 m without resting; up to 20 m if the load can be carried securely on the shoulder.", [("indg143", 8)]),
 (A, "Do the Manual Handling Regulations set specific weight limits?",
  "No. The regulations do not set specific weight limits; the filter guidelines are not safe limits.", [("indg143", 6)]),
 (A, "Is manual handling training enough on its own to make handling safe?",
  "No. Training alone cannot overcome a lack of mechanical aids, badly designed tasks, unsuitable loads or an unsuitable working environment.", [("indg143", 11)]),
 # ---- Lone workers (indg73) ----
 (A, "What is a lone worker?",
  "Someone who works by themselves without close or direct supervision.", [("indg73", 2)]),
 (A, "Is a separate risk assessment legally required for lone workers?",
  "No. There is no legal requirement for a separate risk assessment, but risks to lone workers must be included in the general risk assessment.", [("indg73", 5)]),
 (A, "Which high-risk activities may need at least one other person present instead of a lone worker?",
  "Working in a confined space, near exposed live electricity conductors, and in diving operations, vehicles carrying explosives or fumigation.", [("indg73", 5)]),
 (A, "When might lone workers need to be accompanied at first?",
  "When they are new to a job, undergoing training, doing a job with specific risks, or dealing with new situations.", [("indg73", 12)]),
 (A, "Is an employer responsible for the safety of employees working from home?",
  "Yes. The employer has the same responsibility as for other employees and should accept liability for accident or injury of a homeworker.", [("indg73", 11)]),
 # ---- Work-related stress (indg430) ----
 (A, "What are the six areas covered by HSE's Management Standards for work-related stress?",
  "Demands, Control, Support, Relationships, Role and Change.", [("indg430", 3), ("indg430", 7)]),
 (A, "How much does HSE estimate work-related stress costs society each year?",
  "Around £4 billion each year (with 13.5 million working days lost in 2007/08).", [("indg430", 1)]),
 (A, "Who usually sits on the steering group for tackling work-related stress?",
  "Senior and line managers, health and safety managers, trade union or employee representatives, and human resources and occupational health representatives.", [("indg430", 2)]),
 # ---- Training (indg345) ----
 (A, "Can an employer make employees pay for health and safety training?",
  "No. Training must be provided during working hours and not at the expense of employees.", [("indg345", 4)]),
 (A, "What are the five steps HSE suggests for organising health and safety training?",
  "Decide what training is needed; decide training priorities; choose training methods and resources; deliver the training; check that the training has worked.", [("indg345", 3), ("indg345", 4), ("indg345", 5)]),
 (A, "Which employees have particular health and safety training needs?",
  "New recruits, people changing jobs or taking on extra responsibilities, young employees, employee or safety representatives, and people whose skills need refresher training.", [("indg345", 3)]),
 # ---- across documents ----
 (A, "Do I need to write down my risk assessment if I have fewer than five employees?",
  "No, it is not required with fewer than five employees, but it is useful; with five or more employees it must be written down.", [("indg36", 2), ("indg143", 10), ("indg73", 4)]),
 # ---- out of scope: must be refused ----
 (O, "What is the national minimum wage in the UK?", None, []),
 (O, "How many days of paid annual leave is an employee entitled to?", None, []),
 (O, "What is the capital of Pakistan?", None, []),
 (O, "What colour label does a CO2 fire extinguisher have?", None, []),
 (O, "At what noise level must employers provide hearing protection?", None, []),
 (O, "How often must forklift trucks be thoroughly examined?", None, []),
 (O, "What is the maximum average working week under the Working Time Regulations?", None, []),
 (O, "Who won the 2022 FIFA World Cup?", None, []),
 (O, "What is the fine for failing to report an accident under RIDDOR?", None, []),
 (O, "How many weeks of statutory maternity pay can an employee get?", None, []),
 # ---- Urdu (bonus): answer in Urdu, same gold pages ----
 (U, "دفتر میں کم از کم درجہ حرارت کتنا ہونا چاہیے؟", "دفتر جیسے بیٹھ کر کام والی جگہ میں کم از کم 16 ڈگری سینٹی گریڈ۔", [("indg244", 2)]),
 (U, "فرسٹ ایڈ باکس میں کتنے جراثیم سے پاک پلاسٹر رکھنے چاہئیں؟", "کم خطرے والی جگہ کے لیے 20 الگ الگ پیک شدہ پلاسٹر۔", [("indg214", 2)]),
 (U, "اکیلے کام کرنے والا کارکن کسے کہتے ہیں؟", "وہ شخص جو قریبی یا براہِ راست نگرانی کے بغیر اکیلے کام کرتا ہے۔", [("indg73", 2)]),
 (U, "RIDDOR کے تحت کتنے دن کام سے غیر حاضری والی چوٹ رپورٹ کرنی ہوتی ہے؟", "سات مسلسل دنوں سے زیادہ، حادثے کا دن شامل نہیں۔", [("indg453", 2), ("indg453", 4)]),
 (U, "کام کے ذہنی دباؤ کے لیے HSE کے چھ انتظامی معیار کون سے ہیں؟", "مطالبات، کنٹرول، تعاون، تعلقات، کردار اور تبدیلی۔", [("indg430", 3)]),
]

out = Path(__file__).with_name("qa.jsonl")
with out.open("w", encoding="utf-8") as f:
    for i, (kind, q, ref, gold) in enumerate(rows, 1):
        f.write(json.dumps({"id": f"q{i:02d}", "type": kind, "question": q, "reference": ref,
                            "gold": [{"doc": d, "page": p} for d, p in gold]}, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} questions to {out}:",
      {k: sum(r[0] == k for r in rows) for k in (A, O, U)})
