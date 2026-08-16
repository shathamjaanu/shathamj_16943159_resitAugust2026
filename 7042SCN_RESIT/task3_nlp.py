

import os
import random
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import nltk
from nltk.tokenize import RegexpTokenizer
from nltk.stem import PorterStemmer
from nltk.classify import NaiveBayesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, 'results', 'task3')
os.makedirs(OUT_DIR, exist_ok=True)
RANDOM_SEED = 42
STOP_WORDS = {'so', 'were', 'into', 'if', 'discharge', 'hers', 'mild', 'follow-up', 'outpatient', 'commenced', 'he', 'performed', 'her', 'i', 'ours', 'there', 'admitted', 'had', 'will', 'this', 'my', 'at', 'have', 'by', 'who', 'it', 'arranged', 'their', 'your', 'was', 'for', 'a', 'him', 'patient', 'than', 'what', 'we', 'them', 'on', 'his', 'our', 'me', 'discharged', 'where', 'be', 'been', 'is', 'an', 'acute', 'following', 'they', 'from', 'with', 'of', 'when', 'you', 'its', 'known', 'she', 'the', 'being', 'admission', 'day', 'to', 'which', 'are', 'review', 'has', 'given', 'that', 'and', 'or', 'normal', 'showed', 'as', 'in'}
TOKENIZER = RegexpTokenizer(r"[A-Za-z]+")
STEMMER = PorterStemmer()

COMPLEX = ['Patient admitted with exacerbation of COPD and type 2 diabetes mellitus. Commenced on IV antibiotics, '
 'nebulised salbutamol and sliding-scale insulin. Respiratory function improved over 72 hours. Discharged '
 'with outpatient follow-up.',
 'Admitted following acute MI. Troponin elevated at 1.2. Underwent primary PCI with drug-eluting stent to '
 'LAD. Post-procedure echocardiogram showed EF 45%. Commenced dual antiplatelet therapy and statin. '
 'Cardiology review in 4 weeks.',
 'Elderly patient with known CKD stage 3 and hypertension admitted with AKI. Creatinine peaked at 320 '
 'umol/L. Renal team reviewed; IV fluids and nephrotoxic medications withheld. Discharged with renal clinic '
 'referral.',
 'Patient with metastatic colorectal cancer admitted for cycle 6 of FOLFOX chemotherapy. Neutropenic sepsis '
 'developed on day 3. Broad-spectrum antibiotics commenced. Recovered after 5 days. Oncology follow-up '
 'arranged.',
 'Admitted with new-onset atrial fibrillation and fast ventricular rate. Rate controlled with IV metoprolol. '
 'Anticoagulation initiated with apixaban. Echocardiogram pending. Cardiology outpatient appointment booked.',
 'Patient with poorly controlled type 1 diabetes admitted in DKA. pH 7.18 on arrival. Fixed-rate insulin '
 'infusion commenced per DKA protocol. Resolved over 18 hours. Insulin regimen adjusted.',
 'Admitted with acute decompensated heart failure. BNP 2400. IV furosemide commenced with daily fluid '
 'balance monitoring. Weight reduced by 4 kg over admission. Discharged on increased oral diuretics with '
 'community HF nurse input.',
 'Patient with rheumatoid arthritis on methotrexate admitted with pneumonia. Methotrexate withheld. IV '
 'co-amoxiclav commenced. CRP fell from 280 to 45 over 5 days. Rheumatology review prior to discharge.',
 'Admitted following TIA. MRI DWI showed small cortical infarct. Carotid Doppler showed 70% stenosis. '
 'Commenced dual antiplatelet therapy. Referred to vascular surgery for carotid endarterectomy.',
 'Patient with known epilepsy admitted following prolonged tonic-clonic seizure. Lorazepam administered '
 'pre-hospital. Levetiracetam dose increased. EEG arranged. Neurology review in 6 weeks.',
 'Admitted with septic arthritis of right knee. Joint aspirated; Staphylococcus aureus grown on culture. IV '
 'flucloxacillin commenced. Orthopaedic washout performed. Discharged on oral antibiotics.',
 'Patient with liver cirrhosis admitted with hepatic encephalopathy. Ammonia elevated. Lactulose and '
 'rifaximin commenced. Hepatology review. Listed for liver transplant assessment.',
 'Admitted following fall with fractured neck of femur. Medically optimised. Dynamic hip screw inserted '
 'under spinal anaesthesia. Physiotherapy commenced day 1 post-op. Discharged to rehabilitation unit.',
 "Patient with known Crohn's disease admitted with acute flare. CRP 180. IV hydrocortisone commenced. "
 'Gastroenterology review. CT abdomen showed no abscess. Biologics referral made.',
 'Admitted with community-acquired pneumonia requiring HDU-level care. CURB-65 score 4. IV '
 'piperacillin-tazobactam and clarithromycin commenced. Oxygen requirements peaked at 10L. Discharged day 8.',
 'Patient with multiple myeloma admitted with hypercalcaemia. Calcium 3.4 mmol/L. IV fluids and zoledronic '
 'acid administered. Haematology review. CT showed new lytic lesion. Radiotherapy referral made.',
 'Admitted with acute pancreatitis secondary to gallstones. Amylase 1800. Nil by mouth, IV fluids, '
 'analgesia. ERCP performed on day 3. Cholecystectomy planned as outpatient.',
 'Patient with poorly controlled asthma admitted with acute severe attack. PEFR 30% predicted on arrival. IV '
 'magnesium sulphate administered. Commenced on high-dose inhaled corticosteroid.',
 'Admitted with new diagnosis of type 2 diabetes. HbA1c 98 mmol/mol. Commenced on metformin and dietary '
 'advice given. Diabetes education programme referral made. Ophthalmology and podiatry screening arranged.',
 'Patient with known AF admitted with haemorrhagic stroke. Anticoagulation withheld. Neurology and '
 'haematology review. MDT discussion regarding anticoagulation restart timing. Rehabilitation referral made.',
 'Admitted with severe sepsis secondary to urinary tract infection. Lactate 3.2. Sepsis 6 bundle initiated. '
 'Blood cultures positive for E. coli. IV meropenem commenced. ITU review.',
 'Patient with end-stage renal disease on haemodialysis admitted with tunnelled line infection. Line '
 'removed. Vancomycin commenced. New line inserted after 48 hours. Renal team follow-up.',
 'Admitted with acute limb ischaemia. Ankle-brachial index 0.3. Emergency embolectomy performed. '
 'Post-operative anticoagulation commenced. Vascular surgery follow-up in 2 weeks.',
 'Patient with systemic lupus erythematosus admitted with lupus nephritis. Renal biopsy showed class IV '
 'disease. High-dose prednisolone and mycophenolate mofetil commenced. Rheumatology and nephrology '
 'co-management.',
 'Admitted following overdose of paracetamol. NAC protocol commenced. LFTs monitored 4-hourly. Psychiatric '
 'assessment performed. Safeguarding referral made. Discharged with CMHT follow-up.',
 'Patient with known COPD admitted with type 2 respiratory failure. NIV commenced. Blood gas improved from '
 'pH 7.28 to 7.38 over 12 hours. Respiratory physiotherapy. Pulmonary rehabilitation referral.',
 'Admitted with acute kidney injury on background of hypertension and diabetes. Creatinine 280. Nephrotoxins '
 'stopped. Renal USS normal. Renal outpatient follow-up arranged.',
 'Patient with breast cancer on adjuvant chemotherapy admitted with febrile neutropenia. G-CSF administered. '
 'Blood cultures negative. Recovered after 4 days. Oncology review before next cycle.',
 "Admitted with new diagnosis of Addison's disease. Cortisol undetectable. IV hydrocortisone commenced. "
 'Endocrinology review. Commenced on oral hydrocortisone and fludrocortisone.',
 "Patient with Parkinson's disease admitted following aspiration pneumonia. IV antibiotics commenced. SALT "
 'review. PEG feeding considered. Palliative care team involved. Discharge to nursing home arranged.',
 'Admitted with acute angle-closure glaucoma. IOP 58 mmHg. IV acetazolamide and topical pilocarpine '
 'administered. Ophthalmology review. Laser iridotomy performed. Fellow eye treated prophylactically.',
 'Patient with known HIV on HAART admitted with PCP pneumonia. High-flow oxygen commenced. IV co-trimoxazole '
 'started. CD4 count 45. Adherence counselling. Infectious diseases follow-up.',
 'Admitted with hypertensive emergency. BP 240/130. IV labetalol commenced. Gradual reduction over 24 hours. '
 'Renal and cardiac investigations. Antihypertensive regimen optimised.',
 'Patient with type 1 diabetes and gastroparesis admitted with recurrent vomiting and hypoglycaemia. Gastric '
 'emptying study arranged. Metoclopramide commenced. Dietitian review. Insulin timing adjusted.',
 'Admitted with acute-on-chronic liver failure. Child-Pugh C. Ascites tapped. SBP excluded. Terlipressin '
 'commenced for hepatorenal syndrome. Hepatology review. Palliative care discussion.',
 'Patient with sickle cell disease admitted with vaso-occlusive crisis. IV fluids, analgesia, and oxygen '
 'commenced. Exchange transfusion considered. Haematology review. Hydroxycarbamide dose reviewed.',
 'Admitted following road traffic accident with multiple rib fractures and haemopneumothorax. Chest drain '
 'inserted. Analgesia optimised. Respiratory physiotherapy. Discharged day 6.',
 'Patient with known epilepsy admitted with status epilepticus. IV lorazepam then levetiracetam '
 'administered. Transferred to HDU. MRI brain normal. Neurology review. Medication adjusted.',
 'Admitted with new diagnosis of pulmonary embolism. CTPA confirmed bilateral PE. PESI score high-risk. '
 'Commenced on LMWH then DOAC. Thrombophilia screen sent. Haematology follow-up.',
 'Patient with inflammatory bowel disease admitted with toxic megacolon. Abdominal XR showed colonic '
 'dilatation. IV steroids commenced. Surgical review. Colectomy performed on day 3.',
 'Admitted with acute psychosis. Risperidone commenced. Mental Health Act assessment. Admitted under Section '
 '2. Psychiatry review. Safeguarding and social work involved.',
 'Patient with known aortic stenosis admitted with syncope. Echo showed AVA 0.7 cm2. Referred to TAVI MDT. '
 'Anticoagulation reviewed. Cardiology outpatient arranged.',
 'Admitted with acute cholangitis. Bilirubin 180. ERCP performed. Stone extracted. IV antibiotics commenced. '
 'LFTs improving. Hepatobiliary follow-up arranged.',
 'Patient with motor neurone disease admitted with respiratory failure. NIV commenced. Palliative care team '
 'involved. Advance care planning discussion. Discharged with community palliative support.',
 'Admitted with acute angle-closure glaucoma. Ophthalmology review. Laser iridotomy performed bilaterally. '
 'IOP normalised. Outpatient review in 2 weeks.',
 'Patient with known CKD admitted with hyperkalaemia. K+ 6.8 mmol/L. Calcium gluconate and insulin-dextrose '
 'administered. Calcium resonium commenced. Renal team review. Dialysis considered.',
 'Admitted with acute severe ulcerative colitis. Mayo score 9. IV hydrocortisone commenced. Stool cultures '
 'sent. Gastroenterology review. Infliximab rescue therapy initiated.',
 'Patient with known schizophrenia admitted following medication non-compliance. Clozapine restarted under '
 'monitoring. Clozapine clinic referral. Community mental health team notified.',
 'Admitted with new diagnosis of giant cell arteritis. CRP 145. High-dose prednisolone commenced. Temporal '
 'artery biopsy arranged. Ophthalmology review to exclude visual involvement.',
 'Patient with known aortic aneurysm admitted with rupture. Emergency EVAR performed. Post-operative ITU '
 'admission. Discharged day 10. Vascular surgery follow-up.',
 'Admitted with acute meningitis. LP showed bacterial infection. IV ceftriaxone and dexamethasone commenced. '
 'Public Health notified. Contacts traced and given prophylaxis.',
 'Patient with known multiple sclerosis admitted with acute relapse. IV methylprednisolone administered for '
 '3 days. MRI brain showed new enhancing lesion. Neurology review. DMT escalation discussed.',
 'Admitted with acute severe asthma. PEFR 25% predicted. IV magnesium, salbutamol nebulisers, and IV '
 'hydrocortisone. HDU monitoring. Respiratory review. Discharged day 4.',
 'Patient with known myeloma admitted with cord compression. MRI spine confirmed. Dexamethasone commenced. '
 'Radiotherapy arranged urgently. Neurosurgery review.',
 'Admitted with new-onset seizures. MRI brain showed high-grade glioma. Neurosurgery review. Biopsy '
 'performed. Neuro-oncology MDT discussion. Dexamethasone commenced.',
 'Patient with known heart failure admitted with cardiogenic shock. Inotropes commenced. Cardiology ITU '
 'admission. IABP inserted. Cardiac transplant assessment initiated.',
 'Admitted with acute limb ischaemia secondary to embolism. Emergency thrombectomy performed. '
 'Anticoagulation commenced. Vascular surgery follow-up. Echocardiogram to identify source.',
 "Patient with known Addison's disease admitted with adrenal crisis. IV hydrocortisone 200 mg stat. IV "
 'fluids commenced. Precipitating infection treated. Endocrinology review.',
 'Admitted with acute liver failure secondary to paracetamol overdose. NAC infusion commenced. LFTs '
 'monitored. Hepatology review. Liver transplant assessment initiated.',
 'Patient with known COPD and cor pulmonale admitted with decompensated right heart failure. IV diuretics '
 'commenced. Oxygen titrated. Respiratory and cardiology co-management.',
 "Admitted with new diagnosis of Cushing's syndrome. 24-hour urinary cortisol elevated. MRI pituitary showed "
 'adenoma. Endocrinology review. Neurosurgery referral for trans-sphenoidal surgery.',
 'Patient with known SLE admitted with pericarditis. Echo showed pericardial effusion. IV NSAIDs and '
 'colchicine commenced. Rheumatology review. Immunosuppression adjusted.',
 'Admitted with acute renal colic and obstructive uropathy. CT KUB showed 8 mm ureteric stone. Urology '
 'review. Nephrostomy inserted. Stone fragmentation planned.',
 "Patient with known Parkinson's disease admitted with falls and confusion. Medication review performed. "
 'Dopaminergic therapy adjusted. Geriatric assessment. Physiotherapy and OT review.',
 'Admitted with new diagnosis of haematological malignancy. Bone marrow biopsy performed. Haematology '
 'review. Chemotherapy planning commenced. Central line inserted.',
 'Patient with known aortic dissection admitted with acute extension. Emergency cardiothoracic surgery '
 'performed. ITU admission. Discharged day 14 with cardiology follow-up.',
 'Admitted with acute-on-chronic respiratory failure. ABG showed pH 7.22, pCO2 9.2. NIV commenced. '
 'Respiratory team review. Palliative care discussion regarding escalation ceiling.',
 'Patient with known inflammatory arthritis admitted with septic joint. Joint aspirated. Culture positive. '
 'IV antibiotics commenced. Rheumatology review. DMARD withheld.',
 'Admitted with new diagnosis of Guillain-Barre syndrome. Nerve conduction studies confirmed. IVIG '
 'commenced. Neurology review. Respiratory monitoring.',
 'Patient with known coeliac disease admitted with refractory symptoms. Endoscopy and biopsy performed. '
 'Gastroenterology review. Dietitian input. Immunosuppression considered.',
 'Admitted with acute severe headache. CT head normal. LP showed xanthochromia. Subarachnoid haemorrhage '
 'confirmed. Neurosurgery review. Coiling performed.',
 'Patient with known hypertrophic cardiomyopathy admitted with VT. Amiodarone commenced. ICD implantation '
 'arranged. Cardiology review. Genetic counselling offered.',
 'Admitted with new diagnosis of systemic vasculitis. ANCA positive. Renal biopsy showed crescentic GN. '
 'Cyclophosphamide and prednisolone commenced. Nephrology review.',
 'Patient with known chronic pancreatitis admitted with acute flare. Amylase 900. Pain management optimised. '
 'Endocrinology review for exocrine insufficiency. Dietitian input.',
 'Admitted with acute decompensated cirrhosis. Variceal bleed confirmed on endoscopy. Terlipressin and '
 'octreotide commenced. TIPSS procedure performed. Hepatology ITU care.',
 'Patient with type 2 diabetes and peripheral arterial disease admitted with infected diabetic foot ulcer. '
 'Vascular surgery review. IV antibiotics commenced. Debridement performed.',
 'Admitted with new diagnosis of pulmonary fibrosis. HRCT confirmed UIP pattern. Lung function tests showed '
 'FVC 55%. Respiratory review. Antifibrotic therapy commenced.']
STANDARD = ['Patient admitted with right lower lobe pneumonia. CRP 85. Commenced on oral amoxicillin. Apyrexial within '
 '48 hours. Discharged on day 3 with GP follow-up.',
 'Admitted following uncomplicated appendicectomy. Laparoscopic procedure performed under general '
 'anaesthesia. Tolerating oral fluids. Discharged day 2 with outpatient review.',
 'Patient admitted with urinary tract infection. MSU grew E. coli. Commenced on trimethoprim. Symptoms '
 'resolved within 48 hours. Discharged with 7-day course to complete.',
 'Admitted with first episode of gout affecting right first MTP joint. Commenced on naproxen and colchicine. '
 'Swelling and pain resolved. Allopurinol to be started by GP.',
 'Patient admitted for elective total knee replacement. Procedure uncomplicated. Physiotherapy commenced day '
 '1. Discharged day 3 with community physiotherapy arranged.',
 'Admitted with acute low back pain. No red flags identified. Analgesia commenced. Physiotherapy review. MRI '
 'not indicated. Discharged with self-management advice.',
 'Patient admitted with cellulitis of left leg. Commenced on IV flucloxacillin. Erythema markings made. '
 'Improvement noted at 48 hours. Stepped down to oral antibiotics. Discharged day 4.',
 'Admitted with mild head injury following fall. GCS 15 throughout. CT head normal. Observed for 4 hours. '
 'Discharged with head injury advice leaflet and GP follow-up.',
 'Patient admitted for elective inguinal hernia repair. Procedure performed under local anaesthesia. No '
 'complications. Discharged same day with wound care instructions.',
 'Admitted with acute gastroenteritis. Oral rehydration commenced. Stool cultures sent. Symptoms resolved '
 'within 24 hours. Discharged with dietary advice.',
 'Patient admitted with viral upper respiratory tract infection. Chest XR normal. No antibiotic indicated. '
 'Symptomatic treatment prescribed. Discharged with safety-netting advice.',
 'Admitted with simple wrist fracture following fall. Manipulation under local anaesthesia performed. '
 'Plaster applied. Fracture clinic follow-up in one week.',
 'Patient admitted for elective cholecystectomy. Laparoscopic procedure uncomplicated. Tolerating diet. '
 'Discharged day 2 with outpatient review.',
 'Admitted with mild asthma exacerbation. PEFR 65% predicted. Salbutamol nebulisers and oral prednisolone '
 'commenced. PEFR improved to 85%. Discharged with inhaler technique review.',
 'Patient admitted with benign paroxysmal positional vertigo. Epley manoeuvre performed. Symptoms resolved. '
 'Discharged with vestibular exercises.',
 'Admitted with acute urinary retention. Catheterised. Residual volume 600 mL. Commenced on tamsulosin. '
 'Trial without catheter arranged for outpatient.',
 'Patient admitted with soft tissue injury following sports collision. XR normal. Analgesia prescribed. '
 'Physiotherapy referral made. Discharged with RICE advice.',
 'Admitted with mild dehydration secondary to vomiting. IV fluids commenced. Antiemetics given. Tolerating '
 'oral fluids within 12 hours. Discharged with dietary advice.',
 'Patient admitted for elective carpal tunnel decompression. Procedure performed under local anaesthesia. No '
 'complications. Discharged same day with wound care instructions.',
 'Admitted with acute tonsillitis. Commenced on penicillin V. Throat swab sent. Symptoms improving at 48 '
 'hours. Discharged to complete oral antibiotics.',
 'Patient admitted with simple cystitis. Commenced on nitrofurantoin. Symptoms resolved within 24 hours. '
 'Discharged with advice to increase fluid intake.',
 'Admitted with mild allergic reaction following bee sting. Antihistamine and oral prednisolone '
 'administered. Observed for 4 hours. Discharged with EpiPen prescription.',
 'Patient admitted for elective varicose vein surgery. Procedure uncomplicated. Compression bandaging '
 'applied. Discharged same day with wound care instructions.',
 'Admitted with acute otitis media. Commenced on amoxicillin. Pain controlled with paracetamol. Symptoms '
 'improving. Discharged with GP follow-up.',
 'Patient admitted with acute sinusitis. Nasal decongestant and saline irrigation advised. No antibiotic '
 'indicated. Discharged with self-management advice.',
 'Admitted with mild iron deficiency anaemia. Haemoglobin 95 g/L. Oral iron commenced. Dietary advice given. '
 'GP follow-up for repeat blood tests in 6 weeks.',
 'Patient admitted for elective cataract surgery. Procedure performed under local anaesthesia. No '
 'complications. Discharged same day with eye drop instructions.',
 'Admitted with acute conjunctivitis. Chloramphenicol drops commenced. Symptoms improving within 24 hours. '
 'Discharged with hygiene advice.',
 'Patient admitted with minor laceration requiring suturing. Wound cleaned and sutured under local '
 'anaesthesia. Discharged with wound care instructions and suture removal date.',
 'Admitted with acute ankle sprain following sporting injury. XR normal. Analgesia prescribed. Discharged '
 'with RICE advice and physiotherapy referral.',
 'Patient admitted for elective tonsillectomy. Procedure uncomplicated. Tolerating soft diet. Discharged day '
 '1 with post-operative instructions.',
 'Admitted with mild hypertension on routine check. BP 158/96. Commenced on amlodipine. GP follow-up for BP '
 'monitoring in 2 weeks.',
 'Patient admitted with acute dental abscess. IV antibiotics commenced. Dental review performed. Incision '
 'and drainage. Discharged on oral antibiotics with dental follow-up.',
 'Admitted with mild concussion following fall. GCS 15 throughout. CT head normal. Discharged with '
 'concussion advice and GP follow-up.',
 'Patient admitted with acute viral gastroenteritis. Oral rehydration commenced. Symptoms resolved within 24 '
 'hours. Discharged with hygiene and dietary advice.',
 'Patient admitted for elective circumcision. Procedure performed under general anaesthesia. No '
 'complications. Discharged same day with wound care instructions.',
 'Admitted with acute episode of palpitations. ECG showed sinus tachycardia. Thyroid function normal. '
 'Discharged with Holter monitor arranged.',
 'Patient admitted with mild exacerbation of eczema. Topical steroids and emollients prescribed. Dermatology '
 'outpatient follow-up arranged.',
 'Admitted with acute haemorrhoids. Analgesia and stool softeners commenced. Surgical review. Discharged '
 'with dietary advice and outpatient referral.',
 'Patient admitted with acute migraine. IV metoclopramide and sumatriptan administered. Symptoms resolved. '
 'Discharged with migraine action plan.',
 'Admitted with acute episode of anxiety. Mental state examination normal. No psychiatric admission '
 'required. Discharged with GP referral for CBT.',
 'Patient admitted with mild hyperthyroidism. TFTs reviewed. Carbimazole commenced. Endocrinology outpatient '
 'arranged. Discharged with monitoring instructions.',
 'Admitted with acute episode of epistaxis. Anterior pack inserted. Bleeding controlled. Discharged with ENT '
 'outpatient follow-up.',
 'Patient admitted for elective hysteroscopy. Procedure performed under general anaesthesia. No '
 'complications. Discharged same day.',
 'Admitted with mild dehydration in elderly patient. IV fluids commenced. Tolerating oral fluids within 8 '
 'hours. Discharged with community support arranged.',
 'Patient admitted with acute episode of back pain with sciatica. MRI not indicated acutely. Analgesia '
 'optimised. Physiotherapy referral made. Discharged with self-management advice.',
 'Admitted with acute episode of pleuritic chest pain. ECG and troponin normal. CXR normal. D-dimer '
 'negative. Discharged with GP follow-up.',
 'Patient admitted with mild community-acquired pneumonia. CURB-65 score 1. Oral antibiotics commenced. '
 'Discharged day 2 with GP follow-up.',
 'Admitted with acute episode of dizziness. Neurological examination normal. BP normal. Discharged with GP '
 'follow-up and vestibular exercises.',
 'Patient admitted with minor burn to hand. Wound cleaned and dressed. Burns unit review not required. '
 'Discharged with dressing change instructions.',
 'Admitted with acute episode of urticaria. Antihistamine and short course of prednisolone commenced. '
 'Discharged with allergy clinic referral.',
 'Patient admitted with mild hypoglycaemia. Glucose 2.8. Oral glucose administered. Glucose normalised. '
 'Diabetic nurse review. Insulin dose adjusted.',
 'Admitted with acute episode of nausea and vomiting post-chemotherapy. Antiemetics administered. Symptoms '
 'controlled. Discharged with antiemetic prescription.',
 'Patient admitted with acute episode of constipation. Enema administered. Bowel opened. Discharged with '
 'laxative prescription and dietary advice.',
 'Admitted with acute episode of haematuria. MSU sent. Urology review. Flexible cystoscopy arranged. '
 'Discharged with urology outpatient follow-up.',
 'Patient admitted with mild exacerbation of psoriasis. Topical treatment optimised. Dermatology review. '
 'Discharged with outpatient follow-up.',
 'Admitted with acute episode of insomnia and fatigue. Mental state examination normal. Sleep hygiene advice '
 'given. GP follow-up arranged.',
 'Patient admitted with acute episode of chest wall pain. ECG normal. Troponin negative. Musculoskeletal '
 'cause confirmed. Discharged with analgesia.',
 'Admitted with acute episode of knee pain. XR normal. Physiotherapy referral made. Analgesia prescribed. '
 'Discharged with self-management advice.',
 'Patient admitted with mild anaemia of chronic disease. Haemoglobin 100 g/L. Underlying cause investigated. '
 'Discharged with GP follow-up for repeat bloods.',
 'Admitted with acute episode of shoulder pain. XR normal. Physiotherapy referral made. Analgesia '
 'prescribed. Discharged with exercise programme.',
 'Patient admitted with acute episode of abdominal pain. Bloods and imaging normal. Constipation identified. '
 'Discharged with laxatives and dietary advice.',
 'Admitted with acute episode of tinnitus. Audiometry arranged. ENT review. No acute cause identified. '
 'Discharged with ENT outpatient follow-up.',
 'Patient admitted with mild exacerbation of hay fever. Antihistamine and nasal steroid spray prescribed. '
 'Discharged with allergy clinic referral.',
 'Admitted with acute episode of hip pain. XR normal. Physiotherapy referral made. Analgesia prescribed. '
 'Discharged with self-management advice.',
 'Patient admitted with mild dehydration secondary to diarrhoea. Oral rehydration commenced. Stool cultures '
 'sent. Discharged with dietary advice.',
 'Admitted with acute episode of elbow pain following tennis. XR normal. Physiotherapy referral made. '
 'Discharged with self-management advice.',
 'Patient admitted with mild exacerbation of rosacea. Topical metronidazole prescribed. Dermatology review. '
 'Discharged with outpatient follow-up.',
 'Admitted with acute episode of foot pain. XR normal. Podiatry referral made. Analgesia prescribed. '
 'Discharged with footwear advice.',
 'Patient admitted with mild exacerbation of irritable bowel syndrome. Dietary advice given. Antispasmodic '
 'prescribed. Discharged with gastroenterology outpatient follow-up.',
 'Admitted with acute episode of neck pain. XR normal. Physiotherapy referral made. Analgesia prescribed. '
 'Discharged with self-management advice.',
 'Patient admitted with mild exacerbation of chronic fatigue. Investigations normal. Graded exercise therapy '
 'referral made. Discharged with GP follow-up.',
 'Admitted with acute episode of wrist pain following fall. XR normal. Soft tissue injury confirmed. '
 'Discharged with analgesia and physiotherapy referral.',
 'Patient admitted with mild exacerbation of fibromyalgia. Pain management review. Physiotherapy referral. '
 'Discharged with rheumatology outpatient follow-up.',
 'Admitted with acute episode of pelvic pain. Investigations normal. Gynaecology review. Discharged with '
 'gynaecology outpatient follow-up.']

TEXTS = COMPLEX + STANDARD
LABELS = ['Complex'] * len(COMPLEX) + ['Standard'] * len(STANDARD)


def preprocess_nltk(text):
    tokens = TOKENIZER.tokenize(text.lower())
    return [STEMMER.stem(t) for t in tokens if t not in STOP_WORDS]


def build_vocabulary(training_texts):
    vocabulary = set()
    for text in training_texts:
        vocabulary.update(preprocess_nltk(text))
    return vocabulary


def document_features(text, vocabulary):
    counts = Counter(preprocess_nltk(text))
    return {word: counts[word] for word in vocabulary if counts[word] > 0}


def stratified_folds(labels, n_splits=10, seed=42):
    """Return test-index folds with approximately preserved class balance."""
    rng = random.Random(seed)
    by_class = {}
    for index, label in enumerate(labels):
        by_class.setdefault(label, []).append(index)

    folds = [[] for _ in range(n_splits)]
    for indices in by_class.values():
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % n_splits].append(index)
    return folds


def nltk_cross_validation(texts, labels, n_splits=10):
    folds = stratified_folds(labels, n_splits=n_splits, seed=RANDOM_SEED)
    predictions = [None] * len(texts)

    for test_indices in folds:
        test_set = set(test_indices)
        train_indices = [i for i in range(len(texts)) if i not in test_set]
        train_texts = [texts[i] for i in train_indices]
        vocabulary = build_vocabulary(train_texts)

        training_data = [
            (document_features(texts[i], vocabulary), labels[i])
            for i in train_indices
        ]
        classifier = NaiveBayesClassifier.train(training_data)

        for i in test_indices:
            predictions[i] = classifier.classify(document_features(texts[i], vocabulary))

    return predictions


def metric_summary(true_labels, predicted_labels):
    return {
        'accuracy': accuracy_score(true_labels, predicted_labels),
        'precision': precision_score(true_labels, predicted_labels, pos_label='Complex', zero_division=0),
        'recall': recall_score(true_labels, predicted_labels, pos_label='Complex', zero_division=0),
        'f1': f1_score(true_labels, predicted_labels, pos_label='Complex', zero_division=0),
        'confusion_matrix': confusion_matrix(true_labels, predicted_labels, labels=['Complex', 'Standard'])
    }


def save_figures(nltk_metrics, sklearn_metrics):
    # Figure 1 - class distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(['Complex', 'Standard'], [len(COMPLEX), len(STANDARD)])
    ax.set_ylabel('Number of documents')
    ax.set_title('Figure 1. Class distribution of the synthetic corpus')
    for i, value in enumerate([len(COMPLEX), len(STANDARD)]):
        ax.text(i, value + 1, str(value), ha='center')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig1_class_distribution.png'), dpi=180)
    plt.close()

    # Figure 2 - token-length distribution
    complex_lengths = [len(TOKENIZER.tokenize(t)) for t in COMPLEX]
    standard_lengths = [len(TOKENIZER.tokenize(t)) for t in STANDARD]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(complex_lengths, bins=12, alpha=0.6, label='Complex')
    ax.hist(standard_lengths, bins=12, alpha=0.6, label='Standard')
    ax.set_xlabel('Raw token count')
    ax.set_ylabel('Frequency')
    ax.set_title('Figure 2. Document length distribution')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig2_document_lengths.png'), dpi=180)
    plt.close()

    # Figure 3 - top stemmed terms
    complex_terms = Counter()
    standard_terms = Counter()
    for t in COMPLEX:
        complex_terms.update(preprocess_nltk(t))
    for t in STANDARD:
        standard_terms.update(preprocess_nltk(t))

    top_complex = complex_terms.most_common(12)
    top_standard = standard_terms.most_common(12)
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [x[0] for x in top_complex]
    values = [x[1] for x in top_complex]
    ax.barh(range(len(labels)), values)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel('Frequency')
    ax.set_title('Figure 3. Frequent stemmed terms in Complex cases')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig3_complex_terms.png'), dpi=180)
    plt.close()

    # Figure 4 - confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metrics, title in [
        (axes[0], nltk_metrics, 'NLTK Naive Bayes'),
        (axes[1], sklearn_metrics, 'scikit-learn LinearSVC')
    ]:
        cm = metrics['confusion_matrix']
        ax.imshow(cm)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['Complex', 'Standard'])
        ax.set_yticklabels(['Complex', 'Standard'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
        ax.set_title(title)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha='center', va='center')
    fig.suptitle('Figure 4. Confusion matrices under 10-fold cross-validation')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig4_confusion_matrices.png'), dpi=180)
    plt.close()

    # Figure 5 - metric comparison
    names = ['Accuracy', 'Precision', 'Recall', 'F1']
    nltk_values = [nltk_metrics[k] for k in ['accuracy', 'precision', 'recall', 'f1']]
    sk_values = [sklearn_metrics[k] for k in ['accuracy', 'precision', 'recall', 'f1']]
    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width/2, nltk_values, width, label='NLTK')
    ax.bar(x + width/2, sk_values, width, label='scikit-learn')
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('Score')
    ax.set_title('Figure 5. Model comparison')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig5_metric_comparison.png'), dpi=180)
    plt.close()


def main():
    print(f'Dataset: {len(TEXTS)} documents ({len(COMPLEX)} Complex, {len(STANDARD)} Standard)')

    nltk_predictions = nltk_cross_validation(TEXTS, LABELS, n_splits=10)
    nltk_metrics = metric_summary(LABELS, nltk_predictions)

    sklearn_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ('classifier', LinearSVC(C=1.0, random_state=RANDOM_SEED))
    ])

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    sklearn_predictions = cross_val_predict(sklearn_pipeline, TEXTS, LABELS, cv=cv)
    sklearn_metrics = metric_summary(LABELS, sklearn_predictions)

    print("\nNLTK: stemmed BoW + NaiveBayesClassifier")
    print(f"Accuracy : {nltk_metrics['accuracy']:.4f}")
    print(f"Precision: {nltk_metrics['precision']:.4f}")
    print(f"Recall   : {nltk_metrics['recall']:.4f}")
    print(f"F1       : {nltk_metrics['f1']:.4f}")
    print(nltk_metrics['confusion_matrix'])

    print("\nscikit-learn: TF-IDF + LinearSVC")
    print(f"Accuracy : {sklearn_metrics['accuracy']:.4f}")
    print(f"Precision: {sklearn_metrics['precision']:.4f}")
    print(f"Recall   : {sklearn_metrics['recall']:.4f}")
    print(f"F1       : {sklearn_metrics['f1']:.4f}")
    print(sklearn_metrics['confusion_matrix'])

    save_figures(nltk_metrics, sklearn_metrics)

    print("\nIllustrative conclusion:")
    better = 'scikit-learn LinearSVC' if sklearn_metrics['f1'] >= nltk_metrics['f1'] else 'NLTK Naive Bayes'
    print(f'On this synthetic corpus, {better} has the higher F1 score.')
    print('These results are a programming demonstration, not evidence for clinical deployment.')


if __name__ == '__main__':
    main()
