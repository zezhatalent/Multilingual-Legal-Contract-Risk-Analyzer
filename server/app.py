"""
Multilingual Legal Contract Risk Analyzer
==========================================
FastAPI backend.

Pipeline
--------
1. Detect language (English / Hindi) from Unicode character ranges.
2. Extract clauses with a multilingual section-heading regex.
3. Classify each clause using a scikit-learn TF-IDF vectorizer trained on
   in-memory prototype sentences and keyword lexicons (no model downloads,
   no transformers).
4. Flag clauses that are unusually one-sided or risky by matching curated
   bilingual (English + Hindi) risk-marker patterns against each clause and
   comparing with a fair-terms reference.
5. Compare the extracted contract against a NetworkX "fair-terms" knowledge
   graph and produce a fairness index plus a plain-language summary that a
   non-lawyer can understand.

Run with:  uvicorn server.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Clause-type knowledge base (fair-terms reference)
# ---------------------------------------------------------------------------
# Each entry:
#   label_en / label_hi            : display names for the clause type
#   keywords_en / keywords_hi      : lexicon used by the keyword scorer
#   prototypes                     : prototype sentences for TF-IDF similarity
#   risk_markers                   : (regex_en, regex_hi, weight, severity, explain_en, explain_hi)
#   fair_term_en / fair_term_hi    : description of the fair benchmark
CLAUSE_TYPES: Dict[str, Dict[str, Any]] = {
    "termination": {
        "label_en": "Termination",
        "label_hi": "समाप्ति",
        "keywords_en": ["terminate", "termination", "cancel", "cancellation", "rescind", "expiry", "end of this agreement", "terminate this agreement"],
        "keywords_hi": ["समाप्ति", "समापन", "रद्द", "विच्छेद", "समझौते का अंत", "समाप्त करने"],
        "prototypes": [
            "Either party may terminate this agreement upon thirty days written notice",
            "This agreement may be terminated by mutual written consent of both parties",
            "Termination for convenience requires reasonable advance notice to the other party",
            "Upon termination, accrued rights and obligations survive until fulfilled",
        ],
        "risk_markers": [
            (r"\bat\s+any\s+time\b", r"किसी भी समय", 0.25, "One-sided", "Lets one side walk away at any moment with no reason.", "किसी भी समय समाप्ति का अधिकार एकतरफा है।"),
            (r"without\s+cause\b", r"बिना किसी कारण|बिना कारण", 0.20, "One-sided", "Allows termination without any stated reason.", "बिना किसी कारण के समाप्ति की अनुमति।"),
            (r"immediate(ly)?\b", r"तत्काल|तुरंत", 0.15, "Aggressive", "No notice period before the termination takes effect.", "बिना सूचना अवधि के तत्काल समाप्ति।"),
            (r"without\s+(prior\s+)?(written\s+)?notice\b", r"बिना सूचना|बिना लिखित सूचना", 0.25, "Aggressive", "Termination without any written notice.", "बिना लिखित सूचना के समाप्ति।"),
            (r"\b[1-9]\s?days?\b|\b[1-4]\s?weeks?\b", r"[1-9]\s*दिन|[1-4]\s*सप्ताह", 0.20, "Short notice", "Very short notice period (fair contracts usually allow 30+ days).", "बहुत कम सूचना अवधि (निष्पक्ष अनुबंध 30+ दिन देते हैं)।"),
            (r"at\s+its\s+sole\s+discretion\b", r"पूर्ण विवेक|अपने विवेक", 0.30, "One-sided", "Unfettered discretion for a single party.", "केवल एक पक्ष के पूर्ण विवेक पर निर्णय।"),
            (r"termination\s+fee|termination\s+penalty", r"समाप्ति शुल्क|समाप्ति शुल्क", 0.30, "Penalty", "A penalty is charged for early exit.", "समय से पहले बाहर निकलने पर समाप्ति शुल्क।"),
        ],
        "fair_term_en": "Mutual termination right with a reasonable notice period (typically 30+ days).",
        "fair_term_hi": "पारस्परिक समाप्ति अधिकार और उचित सूचना अवधि (सामान्यतः 30+ दिन)।",
    },
    "indemnity": {
        "label_en": "Indemnity",
        "label_hi": "क्षतिपूर्ति",
        "keywords_en": ["indemnify", "indemnification", "indemnity", "hold harmless", "reimburse", "compensate", "defend"],
        "keywords_hi": ["क्षतिपूर्ति", "हर्जाना", "मुआवजा", "प्रतिपूर्ति", "हानि"],
        "prototypes": [
            "Each party shall indemnify the other for losses caused by its own negligence",
            "Indemnification obligations are mutual and capped at the contract value",
            "The parties agree to indemnify and hold each other harmless from third party claims",
            "Indemnity does not extend to losses caused by the receiving party's own misconduct",
        ],
        "risk_markers": [
            (r"indemnify\s+and\s+hold\s+harmless", r"क्षतिपूर्ति और हानि रहित|हानि रहित रखेगा", 0.30, "Broad", "Very broad indemnity wording that can cover nearly any claim.", "अत्यंत व्यापक क्षतिपूर्ति भाषा।"),
            (r"\ball\s+claims?\b|\ball\s+(?:losses|damages|liabilities)\b", r"सभी दावों|सभी हानियों|सभी क्षतियों", 0.20, "Broad", "Indemnity covers every conceivable claim or loss.", "प्रत्येक संभावित दावे या हानि को कवर करता है।"),
            (r"only\s+(?:one\s+)?(?:party|seller|supplier|vendor)\s+shall\s+indemnify|contractor\s+shall\s+indemnify", r"केवल ठेकेदार|ठेकेदार ही", 0.30, "One-sided", "Indemnity flows only one way.", "क्षतिपूर्ति केवल एक तरफा है।"),
            (r"arising\s+out\s+of\s+or\s+in\s+connection\s+with\s+this\s+agreement", r"से उत्पन्न|से जुड़े", 0.15, "Broad", "Very wide causal scope for the indemnity.", "बहुत व्यापक कारण दायरा।"),
            (r"without\s+(any\s+)?limitation|uncapped\b|unlimited\b", r"कोई सीमा नहीं|असीमित", 0.30, "Uncapped", "Indemnity has no financial cap.", "क्षतिपूर्ति की कोई वित्तीय सीमा नहीं।"),
        ],
        "fair_term_en": "Mutual, capped indemnification limited to losses caused by the indemnifying party's own breach or negligence.",
        "fair_term_hi": "पारस्परिक, सीमित क्षतिपूर्ति जो केवल अपने उल्लंघन या लापरवाही से हुई हानि तक सीमित हो।",
    },
    "liability": {
        "label_en": "Liability",
        "label_hi": "देयता",
        "keywords_en": ["liability", "liable", "damages", "consequential", "indirect loss", "limit of liability", "cap"],
        "keywords_hi": ["देयता", "उत्तरदायी", "हानि", "क्षति", "सीमा"],
        "prototypes": [
            "Neither party is liable for indirect or consequential damages",
            "Total aggregate liability of each party is capped at the fees paid",
            "Liability for negligence or breach of confidentiality is not excluded",
            "Both parties accept liability for losses caused by their own wilful misconduct",
        ],
        "risk_markers": [
            (r"no\s+liability\b|not\s+be\s+liable\b", r"कोई देयता नहीं|उत्तरदायी नहीं", 0.25, "Exclusion", "One party excludes all liability.", "एक पक्ष सभी देयता को बाहर करता है।"),
            (r"indirect[,]?\s+consequential|consequential\s+(?:or\s+)?indirect", r"अप्रत्यक्ष|परिणामी हानि", 0.15, "Exclusion", "Indirect/consequential loss excluded (common but can be unfair if unlimited).", "आकस्मिक/परोक्ष हानि को बाहर रखा गया।"),
            (r"limited\s+to\s+the\s+(?:fees|amount|sum)\s+paid|aggregate\s+liability.*(?:fees|amount)\s+paid", r"भुगतान की गई फीस|वास्तव में भुगतान", 0.20, "Low cap", "Liability capped at fees already paid, which can be far below the real harm.", "देयता केवल भुगतान की गई फीस तक सीमित।"),
            (r"sole\s+liability\b", r"कंपनी की कोई भी|एकमात्र देयता", 0.20, "One-sided", "The entire burden of liability rests on one party.", "संपूर्ण देयता का भार एक पक्ष पर।"),
            (r"all\s+liability|any\s+liability\s+whatsoever", r"सभी देयता|किसी भी प्रकार की हानि", 0.20, "Broad", "Liability wording that sweeps in every possible claim.", "प्रत्येक संभावित दावे को शामिल करने वाली भाषा।"),
        ],
        "fair_term_en": "Balanced liability with a mutual cap and no carve-outs that let a party escape its own negligence.",
        "fair_term_hi": "संतुलित देयता जिसमें पारस्परिक सीमा हो और लापरवाही से बच निकलने की कोई छूट न हो।",
    },
    "payment": {
        "label_en": "Payment",
        "label_hi": "भुगतान",
        "keywords_en": ["payment", "fees", "invoice", "payable", "interest", "non-refundable", "advance", "penalty", "late payment"],
        "keywords_hi": ["भुगतान", "राशि", "रुपये", "फीस", "ब्याज", "अग्रिम", "देय"],
        "prototypes": [
            "Fees are payable within thirty days of receipt of a valid invoice",
            "Late payments attract interest at a reasonable statutory rate",
            "Payment obligations are described in the attached schedule",
            "Fees are refundable on a pro-rata basis if the service is not provided",
        ],
        "risk_markers": [
            (r"non[-\s]refundable\b", r"गैर-वापसीयोग्य|वापसीयोग्य नहीं", 0.25, "One-sided", "Fees are non-refundable even if the service fails.", "सेवा न मिलने पर भी फीस वापस नहीं होती।"),
            (r"payable\s+in\s+advance\b|full\s+payment.*advance|advance\s+payment\s+of\s+the\s+full", r"अग्रिम भुगतान|पहले अग्रिम", 0.25, "One-sided", "The entire fee is due before any service is delivered.", "सेवा से पहले पूरा भुगतान मांगा गया।"),
            (r"interest\s+(?:at|of)?\s*(?:[2-9][0-9]|1[8-9])\s*%|\b1[8-9]\s*%|\b[2-9][0-9]\s*%\s*per\s*annum", r"[1-9][0-9]\s*%\s*वार्षिक|[2-9][0-9]\s*%", 0.30, "High interest", "Late-payment interest above 18% per annum is aggressive.", "18% से अधिक वार्षिक ब्याज आक्रामक है।"),
            (r"within\s+\d{1,2}\s+days?\b|due\s+within\s+\d{1,2}", r"\d{1,2}\s*दिनों के भीतर", 0.15, "Short window", "Very short payment window (fair: 30 days).", "बहुत कम भुगतान अवधि।"),
            (r"late\s+fee|late\s+payment\s+penalty|daily\s+penalty", r"अतिरिक्त शुल्क|विलंब शुल्क|देरी के", 0.20, "Penalty", "Penalty for late payment beyond normal interest.", "विलंब भुगतान पर जुर्माना।"),
        ],
        "fair_term_en": "Payment within 30 days of invoice, reasonable interest, and pro-rata refunds for unperformed service.",
        "fair_term_hi": "चालान के 30 दिनों के भीतर भुगतान, उचित ब्याज और अधूरी सेवा के लिए आनुपातिक धनवापसी।",
    },
    "confidentiality": {
        "label_en": "Confidentiality",
        "label_hi": "गोपनीयता",
        "keywords_en": ["confidential", "confidentiality", "non-disclosure", "proprietary information", "trade secret", "disclose", "disclosure"],
        "keywords_hi": ["गोपनीय", "गोपनीयता", "प्रकटीकरण", "व्यापार रहस्य"],
        "prototypes": [
            "Each party shall keep the other's confidential information secure",
            "Confidentiality obligations survive termination for a reasonable period",
            "The receiving party may disclose information required by law",
            "Confidential information excludes information already in the public domain",
        ],
        "risk_markers": [
            (r"in\s+perpetuity\b|forever\b|unlimited\s+duration", r"हमेशा के लिए|स्थायी रूप से", 0.30, "Unlimited term", "Confidentiality obligations never expire.", "गोपनीयता दायित्व कभी समाप्त नहीं होते।"),
            (r"survive(s)?\s+the\s+termination|survive(s)?\s+in", r"समाप्ति के बाद बने रहेंगे|उत्तरजीविता", 0.15, "Survival", "Survival term for confidentiality (fair if limited to 1-5 years).", "गोपनीयता की उत्तरजीविता अवधि।"),
            (r"one[-\s]way|only\s+the\s+(?:contractor|supplier|party)\s+shall|solely\s+the\s+obligation\s+of\s+the", r"केवल ठेकेदार|केवल एक पक्ष", 0.25, "One-sided", "Confidentiality binds only one party.", "गोपनीयता केवल एक पक्ष को बांधती है।"),
            (r"without\s+(?:any\s+)?obligation|no\s+obligation\s+to\s+protect", r"कोई दायित्व नहीं होगा|रक्षा का कोई दायित्व", 0.20, "No duty", "One side has no duty to protect shared information.", "एक पक्ष पर सूचना की रक्षा का कोई दायित्व नहीं।"),
        ],
        "fair_term_en": "Mutual confidentiality with a defined term (1-5 years after termination) and legal-requirement exceptions.",
        "fair_term_hi": "पारस्परिक गोपनीयता जिसकी अवधि परिभाषित हो और कानूनी आवश्यकताओं के लिए अपवाद हों।",
    },
    "force_majeure": {
        "label_en": "Force Majeure",
        "label_hi": "बलपूर्वक घटना",
        "keywords_en": ["force majeure", "act of god", "natural disaster", "pandemic", "epidemic", "unforeseeable", "beyond reasonable control"],
        "keywords_hi": ["बलपूर्वक घटना", "ईश्वरीय आपदा", "महामारी", "प्राकृतिक आपदा"],
        "prototypes": [
            "Neither party is liable for failure caused by events beyond its reasonable control",
            "Force majeure events include natural disasters and epidemics",
            "On the occurrence of a force majeure event, performance is suspended",
            "The affected party shall notify the other party of a force majeure event promptly",
        ],
        "risk_markers": [
            (r"does\s+not\s+excuse\s+(?:any\s+)?payment|payment\s+obligations?\s+shall\s+(?:continue|not\s+be\s+waived)", r"भुगतान दायित्व को माफ नहीं|भुगतान दायित्वों", 0.30, "Exclusion", "Force majeure never excuses payment obligations.", "बलपूर्वक घटना भुगतान दायित्वों को माफ नहीं करती।"),
            (r"only\s+(?:the\s+)?(?:contractor|supplier|seller|party\s+a)", r"केवल.*पक्ष", 0.25, "One-sided", "Force majeure protection applies to only one party.", "बलपूर्वक घटना संरक्षण केवल एक पक्ष को मिलता है।"),
            (r"excluding\s+.*(?:strikes?|pandemic|epidemic)|shall\s+not\s+include", r"बाहर रखा|शामिल नहीं", 0.20, "Narrow scope", "Common events are carved out of the definition.", "सामान्य घटनाओं को परिभाषा से बाहर रखा गया।"),
        ],
        "fair_term_en": "Suspension of both parties' obligations for events beyond reasonable control, including epidemics.",
        "fair_term_hi": "नियंत्रण से बाहर की घटनाओं (महामारी सहित) पर दोनों पक्षों के दायित्वों का निलंबन।",
    },
    "arbitration": {
        "label_en": "Arbitration",
        "label_hi": "मध्यस्थता",
        "keywords_en": ["arbitration", "arbitrator", "dispute resolution", "binding arbitration", "conciliation", "mediation", "arbitral"],
        "keywords_hi": ["मध्यस्थता", "विवाद", "विवाद समाधान", "पंच"],
        "prototypes": [
            "Any dispute shall be resolved by arbitration seated at a neutral venue",
            "Either party may refer a dispute to arbitration",
            "The arbitration award shall be final and binding on both parties",
            "The parties shall attempt to resolve disputes through mutual negotiation first",
        ],
        "risk_markers": [
            (r"only\s+(?:the\s+)?(?:company|client|party\s+a)\s+may|at\s+(?:the\s+)?(?:company|client)'s\s+(?:option|discretion)", r"केवल कंपनी ही|कंपनी के विवेक पर", 0.30, "One-sided", "Only one party may choose to arbitrate.", "केवल एक पक्ष मध्यस्थता शुरू कर सकता है।"),
            (r"without\s+right\s+of\s+appeal|no\s+appeal\b", r"अपील के अधिकार के बिना|कोई अपील", 0.15, "No recourse", "No appeal against the decision at all.", "निर्णय के विरुद्ध कोई अपील नहीं।"),
            (r"seated?\s+at\s+the\s+(?:company|client|employer)|(?:company|client)'s\s+registered\s+office", r"कंपनी के पंजीकृत कार्यालय|कंपनी के कार्यालय", 0.20, "Home venue", "Arbitration always happens in one party's home city.", "मध्यस्थता हमेशा एक पक्ष के शहर में होती है।"),
        ],
        "fair_term_en": "Neutral arbitration seat, both parties able to initiate, award final with limited statutory review.",
        "fair_term_hi": "तटस्थ स्थान, दोनों पक्ष मध्यस्थता शुरू कर सकें, निर्णय अंतिम हो।",
    },
    "governing_law": {
        "label_en": "Governing Law",
        "label_hi": "लागू कानून",
        "keywords_en": ["governing law", "jurisdiction", "courts of", "shall be governed", "law of", "venue", "exclusive jurisdiction"],
        "keywords_hi": ["लागू कानून", "न्यायक्षेत्र", "अधिकार क्षेत्र", "शासक कानून"],
        "prototypes": [
            "This agreement shall be governed by the laws of the Republic of India",
            "The parties submit to the exclusive jurisdiction of the courts of New Delhi",
            "The seat of arbitration and governing law are stated in this clause",
            "Disputes shall be subject to the jurisdiction of the competent courts",
        ],
        "risk_markers": [
            (r"exclusive\s+jurisdiction\s+of\s+(?:the\s+)?(?:courts\s+of\s+)?(?:the\s+)?(?:company|client|employer|seller|supplier)(?:'s|\b)", r"अनन्य अधिकार क्षेत्र", 0.25, "Home court", "Disputes must go to the other side's local courts.", "विवाद दूसरे पक्ष के स्थानीय न्यायालय में जाना चाहिए।"),
            (r"foreign\s+(?:law|jurisdiction)|governed\s+by\s+the\s+laws\s+of\s+(?:England|Singapore|New\s+York)", r"विदेशी कानून", 0.15, "Unfamiliar law", "A jurisdiction far from where the work is performed.", "काम के स्थान से दूर का न्यायक्षेत्र।"),
        ],
        "fair_term_en": "Governing law and courts reasonably connected to the location of the parties or the work.",
        "fair_term_hi": "पक्षों या कार्य के स्थान से जुड़ा उचित कानून और न्यायालय।",
    },
    "warranty": {
        "label_en": "Warranty",
        "label_hi": "वारंटी",
        "keywords_en": ["warranty", "warrant", "as is", "guarantee", "defect", "fitness for purpose", "merchantable"],
        "keywords_hi": ["वारंटी", "गारंटी", "प्रत्याभूति", "दोष", "यथा स्थिति"],
        "prototypes": [
            "The supplier warrants the goods against defects for twelve months",
            "Goods are provided as is with all faults and without any warranty",
            "The contractor warrants that services will be performed with reasonable skill",
            "The provider warrants the products are fit for the intended purpose",
        ],
        "risk_markers": [
            (r"\bas\s+is\b|\bwith\s+all\s+faults\b", r"यथा स्थिति|सभी दोषों सहित", 0.30, "No warranty", "Goods/services provided as-is with no guarantee.", "माल बिना किसी गारंटी के 'यथा स्थिति' दिया गया।"),
            (r"without\s+any\s+warranty|disclaim(?:s|ed)?\s+(?:any\s+)?(?:and\s+all\s+)?warranties|no\s+warranty\b", r"कोई वारंटी|गारंटी नहीं|कोई प्रत्याभूति", 0.25, "No warranty", "All warranties are excluded.", "सभी वारंटियां बाहर रखी गईं।"),
            (r"fitness\s+for\s+purpose|merchantab", r"उपयुक्तता|व्यापारिक गुणवत्ता", 0.15, "Implied terms", "Implied warranties excluded (assess against law).", "निहित वारंटियों का बहिष्कार।"),
        ],
        "fair_term_en": "Reasonable defect warranty (e.g. 12 months) and fitness-for-purpose for delivered work.",
        "fair_term_hi": "उचित दोष वारंटी (जैसे 12 माह) और वितरित कार्य के लिए उपयुक्तता की गारंटी।",
    },
    "ip": {
        "label_en": "Intellectual Property",
        "label_hi": "बौद्धिक संपदा",
        "keywords_en": ["intellectual property", "copyright", "patent", "trademark", "assigned", "assigns", "license", "licence", "work product", "grant back", "background ip"],
        "keywords_hi": ["बौद्धिक संपदा", "कॉपीराइट", "पेटेंट", "लाइसेंस", "असाइनमेंट"],
        "prototypes": [
            "All intellectual property created under this agreement is assigned to the client",
            "The contractor retains ownership of pre-existing background intellectual property",
            "The client grants a licence to use its intellectual property for the project",
            "Newly created intellectual property is owned jointly by both parties",
        ],
        "risk_markers": [
            (r"perpetual[,]?\s+irrevocable\b|irrevocable[,]?\s+perpetual", r"स्थायी, अपरिवर्तनीय|अपरिवर्तनीय, स्थायी", 0.30, "Unlimited grant", "Perpetual, irrevocable licence or assignment.", "स्थायी, अपरिवर्तनीय लाइसेंस या हस्तांतरण।"),
            (r"all\s+intellectual\s+property|all\s+right[s]?\s+title\s+and\s+interest", r"सभी बौद्धिक संपदा|सभी अधिकार", 0.20, "Broad", "Every piece of IP goes to one party.", "सारी बौद्धिक संपदा एक पक्ष को जाती है।"),
            (r"grants?\s+(?:back\s+)?to\s+(?:the\s+)?(?:company|client)\b", r"कंपनी को.*लाइसेंस|वापस लाइसेंस", 0.25, "Grant-back", "You must license your own improvements back to the other side.", "अपने सुधार दूसरे पक्ष को वापस लाइसेंस करने होंगे।"),
            (r"waive[s]?\s+all\s+(?:moral\s+)?rights", r"नैतिक अधिकारों सहित|सभी नैतिक अधिकार", 0.20, "Rights waiver", "All moral rights are waived.", "सभी नैतिक अधिकार त्याग दिए गए।"),
        ],
        "fair_term_en": "Client owns newly created IP; contractor keeps background IP; rights limited to the project.",
        "fair_term_hi": "ग्राहक नई रचित संपदा का मालिक; ठेकेदार अपनी पूर्व संपदा रखे; अधिकार परियोजना तक सीमित।",
    },
    "data_protection": {
        "label_en": "Data Protection",
        "label_hi": "डेटा संरक्षण",
        "keywords_en": ["personal data", "data protection", "privacy", "gdpr", "processing", "data subject", "transfer of data", "cross-border"],
        "keywords_hi": ["व्यक्तिगत डेटा", "डेटा संरक्षण", "गोपनीयता", "डेटा स्थानांतरण"],
        "prototypes": [
            "Personal data shall be processed in accordance with applicable data protection law",
            "Cross-border transfer of personal data requires lawful grounds",
            "The processor shall implement appropriate security measures to protect personal data",
            "Data subjects have rights of access, correction and erasure",
        ],
        "risk_markers": [
            (r"waives?\s+(?:any\s+)?(?:data\s+protection|privacy)", r"डेटा संरक्षण.*आपत्ति|गोपनीयता आपत्ति|त्यागता है", 0.30, "Waiver", "One party waives data protection protections.", "एक पक्ष डेटा संरक्षण अधिकार छोड़ देता है।"),
            (r"without\s+consent|may\s+transfer\s+personal\s+data\s+without", r"बिना अतिरिक्त सहमति|बिना सहमति", 0.25, "No consent", "Personal data can be moved without consent.", "बिना सहमति के व्यक्तिगत डेटा स्थानांतरित किया जा सकता है।"),
            (r"no\s+(?:data\s+protection|security|privacy)", r"कोई सुरक्षा|कोई डेटा संरक्षण", 0.25, "No protection", "No protection promised for personal data.", "व्यक्तिगत डेटा के लिए कोई सुरक्षा नहीं।"),
        ],
        "fair_term_en": "Lawful processing, security measures, and consent before cross-border transfer of personal data.",
        "fair_term_hi": "कानूनी प्रसंस्करण, सुरक्षा उपाय और सीमा-पार डेटा स्थानांतरण से पहले सहमति।",
    },
    "renewal": {
        "label_en": "Renewal",
        "label_hi": "नवीनीकरण",
        "keywords_en": ["renew", "renewal", "auto-renew", "automatically renew", "evergreen", "successive terms", "rollover"],
        "keywords_hi": ["नवीनीकरण", "स्वतः नवीनीकरण", "स्वतः नवीकरण"],
        "prototypes": [
            "This agreement may be renewed by mutual written consent",
            "The agreement renews automatically unless either party gives thirty days notice",
            "Renewal terms are negotiated in good faith before the expiry date",
            "Notice of non-renewal must be given at least thirty days before expiry",
        ],
        "risk_markers": [
            (r"automatically\s+renew(s|ed)?\b|auto[-\s]?renew|evergreen", r"स्वतः नवीनीकृत|स्वतः नवीनीकरण", 0.30, "Auto-renewal", "Auto-renewal that locks a party in without consent.", "बिना सहमति के स्वतः नवीनीकरण।"),
            (r"without\s+(?:any\s+)?notice|no\s+notice\s+(?:is\s+)?required\s+(?:to\s+)?(?:terminate|cancel)", r"गैर-नवीनीकरण सूचना.*प्रभावी नहीं|सूचना.*प्रभावी नहीं", 0.25, "No escape", "No notice needed to keep renewing, trapping the party.", "रोकने के लिए कोई सूचना आवश्यक नहीं।"),
            (r"successive\s+terms?|renew(?:s|ed)?\s+for\s+(?:successive|further)", r"लगातार एक-वर्षीय|क्रमिक अवधियों", 0.15, "Rollover", "Evergreen rollover terms.", "लगातार बढ़ने वाले कार्यकाल।"),
        ],
        "fair_term_en": "Renewal requires mutual consent or clear notice windows (30+ days) for opting out.",
        "fair_term_hi": "नवीनीकरण पारस्परिक सहमति से या स्पष्ट सूचना अवधि (30+ दिन) के साथ।",
    },
    "non_compete": {
        "label_en": "Non-Compete",
        "label_hi": "प्रतिस्पर्धा प्रतिबंध",
        "keywords_en": ["non-compete", "noncompete", "compete", "competitive business", "solicit", "poach", "restrictive covenant"],
        "keywords_hi": ["प्रतिस्पर्धा", "प्रतियोगिता", "प्रतिबंध"],
        "prototypes": [
            "The contractor shall not engage in a competing business during the term",
            "Non-compete obligations are limited to a reasonable duration and geography",
            "The parties agree to a non-solicitation covenant for key employees",
            "Restrictive covenants apply only to activities that compete during the engagement",
        ],
        "risk_markers": [
            (r"\b[3-9]\s+years?\b|for\s+a\s+period\s+of\s+[3-9]\s+years", r"[3-9]\s*वर्षों|[3-9]\s*वर्ष तक", 0.30, "Too long", "Non-compete longer than 2 years is rarely enforceable.", "2 वर्ष से अधिक का प्रतिस्पर्धा प्रतिबंध शायद ही लागू हो।"),
            (r"any\s+geograph|worldwide\b|any\s+(?:capacity|field|industry)", r"विश्व में कहीं भी|किसी भी क्षेत्र|किसी भी क्षमता", 0.25, "Too broad", "Non-compete covering every geography and role.", "सभी क्षेत्रों और भूमिकाओं को कवर करता है।"),
            (r"any\s+competitor\b|any\s+business\b", r"किसी भी व्यवसाय|किसी भी प्रतिस्पर्धी", 0.20, "Vague", "So vague it could block legitimate work.", "इतना अस्पष्ट कि कानूनी कार्य भी अवरुद्ध हो।"),
        ],
        "fair_term_en": "Non-compete limited in duration (<=2 years), geography, and scope of activities.",
        "fair_term_hi": "प्रतिस्पर्धा प्रतिबंध अवधि (<=2 वर्ष), क्षेत्र और गतिविधि के दायरे में सीमित।",
    },
    "notice": {
        "label_en": "Notice",
        "label_hi": "सूचना",
        "keywords_en": ["notice", "notify", "written notice", "deemed", "given by email", "notices shall"],
        "keywords_hi": ["सूचना", "अधिसूचना", "सूचित"],
        "prototypes": [
            "All notices shall be in writing and sent by registered post or courier",
            "Notice is deemed received upon actual receipt or five business days after dispatch",
            "Each party shall notify the other promptly of any breach",
            "Notices shall be sent to the addresses stated in this agreement",
        ],
        "risk_markers": [
            (r"deemed\s+received\s+upon\s+dispatch|deemed\s+received\s+on\s+the\s+day\s+of\s+transmission", r"भेजते ही सूचना प्राप्त|भेजने पर सूचना प्राप्त", 0.30, "Deemed service", "Notice counts as received the moment it is sent, even if unread.", "भेजते ही सूचना प्राप्त मानी जाती है।"),
            (r"by\s+email\s+only|email\s+shall\s+constitute", r"केवल ईमेल", 0.15, "Informal", "Notice by email only may be missed.", "केवल ईमेल से सूचना छूट सकती है।"),
        ],
        "fair_term_en": "Written notice with deemed receipt only after a reasonable window and physical delivery options.",
        "fair_term_hi": "लिखित सूचना और उचित समय के बाद ही प्राप्ति मानी जाए।",
    },
}

# ---------------------------------------------------------------------------
# Reference knowledge graph over clause types
# ---------------------------------------------------------------------------
REFERENCE_EDGES: List[tuple] = [
    ("liability", "indemnity", "broadens"),
    ("indemnity", "liability", "reallocates"),
    ("liability", "warranty", "limits"),
    ("warranty", "liability", "limits"),
    ("termination", "notice", "requires"),
    ("termination", "renewal", "relates"),
    ("renewal", "notice", "requires"),
    ("confidentiality", "data_protection", "overlaps"),
    ("data_protection", "confidentiality", "overlaps"),
    ("force_majeure", "payment", "exempts"),
    ("ip", "non_compete", "conflicts"),
    ("arbitration", "governing_law", "relates"),
    ("payment", "liability", "relates"),
]


def build_reference_graph() -> nx.DiGraph:
    G = nx.DiGraph()
    for ctype, meta in CLAUSE_TYPES.items():
        G.add_node(
            ctype,
            label_en=meta["label_en"],
            label_hi=meta["label_hi"],
            fair_term_en=meta["fair_term_en"],
            fair_term_hi=meta["fair_term_hi"],
            node_type="reference",
        )
    for src, tgt, rel in REFERENCE_EDGES:
        if src in G and tgt in G:
            G.add_edge(src, tgt, relation=rel)
    return G


# ---------------------------------------------------------------------------
# Language detection + clause extraction (multilingual)
# ---------------------------------------------------------------------------
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
_DIGITS = r"[0-9०-९]"
HEADING_RE = re.compile(
    r"(?m)^[ \t]*((?:"
    + _DIGITS + r"{1,2}(?:\." + _DIGITS + r"{1,2})*[\.\)]"
    + r"|(?:clause|section|article|कलम|धारा|अनुच्छेद)\s*" + _DIGITS + r"*"
    + r")[ \t]*[:.\-–—]?[ \t]*)(?=\S)",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    dev_chars = len(DEVANAGARI_RE.findall(text))
    return "hi" if dev_chars >= 20 else "en"


def split_clauses(text: str) -> List[tuple]:
    """Split a contract into (heading, body) pairs using multilingual headings."""
    matches = list(HEADING_RE.finditer(text))
    if len(matches) < 2:
        segments = [s.strip() for s in re.split(r"\n\s*\n", text) if s.strip()]
        return [(None, seg) for seg in segments]
    clauses: List[tuple] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        heading = m.group(1).strip()
        body = text[m.end():end].strip()
        if body:
            clauses.append((heading, body))
    return clauses


# ---------------------------------------------------------------------------
# TF-IDF clause classifier (scikit-learn, no transformers)
# ---------------------------------------------------------------------------
_tfidf_vec: Optional[TfidfVectorizer] = None
_tfidf_matrix: Any = None
_tfidf_labels: List[str] = []


def _get_tfidf():
    """Lazily fit the TF-IDF vectorizer on prototype sentences and keywords."""
    global _tfidf_vec, _tfidf_matrix, _tfidf_labels
    if _tfidf_vec is None:
        corpus: List[str] = []
        labels: List[str] = []
        for ctype, meta in CLAUSE_TYPES.items():
            for proto in meta["prototypes"]:
                corpus.append(proto)
                labels.append(ctype)
            for kw in meta["keywords_en"]:
                corpus.append(f"{meta['label_en']} {kw}")
                labels.append(ctype)
        _tfidf_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=True,
            max_features=5000,
            token_pattern=r"(?u)\b\w+\b",
        )
        _tfidf_matrix = _tfidf_vec.fit_transform(corpus)
        _tfidf_labels = labels
    return _tfidf_vec, _tfidf_matrix, _tfidf_labels


def _keyword_score(text: str, meta: Dict[str, Any], lang: str) -> float:
    low = text.lower()
    kws = meta["keywords_en"] if lang == "en" else meta["keywords_hi"] + meta["keywords_en"]
    hits = sum(1 for kw in kws if kw.lower() in low)
    return min(1.0, hits / 3.0)


def classify_clause(text: str, lang: str) -> str:
    """Classify a clause into one of CLAUSE_TYPES (or 'general')."""
    vec, X, labels = _get_tfidf()
    Y = vec.transform([text])
    sims = cosine_similarity(Y, X)[0]
    by_type: Dict[str, float] = defaultdict(float)
    counts: Dict[str, int] = defaultdict(int)
    for i, lab in enumerate(labels):
        by_type[lab] += float(sims[i])
        counts[lab] += 1
    tfidf_scores = {t: by_type[t] / max(1, counts[t]) for t in by_type}
    combined: Dict[str, float] = {}
    for ctype, meta in CLAUSE_TYPES.items():
        combined[ctype] = 0.65 * _keyword_score(text, meta, lang) + 0.35 * tfidf_scores.get(ctype, 0.0)
    best = max(combined, key=combined.get)
    return best if combined[best] >= 0.05 else "general"


# ---------------------------------------------------------------------------
# Risk analysis
# ---------------------------------------------------------------------------
def analyze_clause(text: str, ctype: str) -> Dict[str, Any]:
    meta = CLAUSE_TYPES.get(ctype)
    if meta is None:
        return {"risk_score": 0.0, "risk_level": "Low", "findings": []}
    findings: List[Dict[str, str]] = []
    score = 0.0
    for pattern_en, pattern_hi, weight, severity, expl_en, expl_hi in meta["risk_markers"]:
        matched = False
        try:
            matched = bool(re.search(pattern_en, text, re.IGNORECASE))
        except re.error:
            matched = False
        if not matched:
            try:
                matched = bool(re.search(pattern_hi, text))
            except re.error:
                matched = False
        if matched:
            findings.append({
                "severity": severity,
                "explanation_en": expl_en,
                "explanation_hi": expl_hi,
            })
            score += weight
    score = min(1.0, round(score, 3))
    level = "High" if score >= 0.6 else ("Medium" if score >= 0.3 else "Low")
    return {"risk_score": score, "risk_level": level, "findings": findings}


def _overall_risk(fairness_index: float) -> str:
    if fairness_index >= 0.75:
        return "Low"
    if fairness_index >= 0.6:
        return "Medium"
    return "High"


def _clause_summary_text(clause: Dict[str, Any], lang: str) -> str:
    ctype = clause["type"]
    meta = CLAUSE_TYPES.get(ctype, {})
    label = meta.get("label_hi" if lang == "hi" else "label_en", ctype)
    if clause["risk_level"] == "Low":
        text_en = f"{label}: follows a fair, balanced standard — no one-sided terms detected."
        text_hi = f"{label}: निष्पक्ष और संतुलित है — कोई एकतरफा धारा नहीं मिली।"
        return text_hi if lang == "hi" else text_en
    fair = meta.get("fair_term_hi" if lang == "hi" else "fair_term_en", "")
    detail = "; ".join(f["explanation_hi"] if lang == "hi" else f["explanation_en"] for f in clause["findings"])
    if lang == "hi":
        return f"{label} ({clause['risk_level']} जोखिम): {detail} निष्पक्ष मानदंड: {fair}"
    return f"{label} ({clause['risk_level']} risk): {detail} Fair benchmark: {fair}"


def build_summary(clauses: List[Dict[str, Any]], fairness_index: float) -> Dict[str, Any]:
    high = [c for c in clauses if c["risk_level"] == "High"]
    med = [c for c in clauses if c["risk_level"] == "Medium"]
    low = [c for c in clauses if c["risk_level"] == "Low"]
    overall = _overall_risk(fairness_index)
    points_en = [_clause_summary_text(c, "en") for c in clauses if c["risk_level"] != "Low"]
    points_hi = [_clause_summary_text(c, "hi") for c in clauses if c["risk_level"] != "Low"]
    return {
        "overall_risk": overall,
        "fairness_index": round(fairness_index, 3),
        "flagged_clause_count": len(high) + len(med),
        "high_count": len(high),
        "medium_count": len(med),
        "low_count": len(low),
        "points_en": points_en,
        "points_hi": points_hi,
        "plain_language_en": _to_plain_en(high, med, fairness_index),
        "plain_language_hi": _to_plain_hi(high, med, fairness_index),
    }


def _to_plain_en(high, med, fairness_index) -> str:
    if high:
        return (f"This contract contains {len(high)} clauses that are unusually one-sided or risky. "
                f"They could expose you to termination without notice, unlimited liability, or excessive fees. "
                f"Fairness index: {fairness_index:.2f}/1.00.")
    if med:
        return (f"This contract has {len(med)} clauses with moderate risk. "
                f"A lawyer review is recommended before signing. Fairness index: {fairness_index:.2f}/1.00.")
    return f"This contract is broadly fair. Fairness index: {fairness_index:.2f}/1.00."


def _to_plain_hi(high, med, fairness_index) -> str:
    if high:
        return (f"इस अनुबंध में {len(high)} ऐसी धाराएँ हैं जो एकतरफा या जोखिम भरी हैं। "
                f"इनके कारण बिना नोटिस समाप्ति, असीमित देयता, या अत्यधिक शुल्क जैसे प्रभाव हो सकते हैं। "
                f"निष्पक्षता स्कोर: {fairness_index:.2f}/1.00।")
    if med:
        return (f"इस अनुबंध में {len(med)} मध्यम जोखिम वाली धाराएँ हैं। "
                f"हस्ताक्षर से पहले वकील से परामर्श करें। निष्पक्षता स्कोर: {fairness_index:.2f}/1.00।")
    return f"यह अनुबंध कुल मिलाकर निष्पक्ष है। निष्पक्षता स्कोर: {fairness_index:.2f}/1.00।"


# ---------------------------------------------------------------------------
# Contract analysis orchestration
# ---------------------------------------------------------------------------
def analyze_contract(text: str, requested_lang: str = "auto", name: str = "Untitled") -> Dict[str, Any]:
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Contract text cannot be empty.")

    detected = detect_language(text)
    lang = detected if requested_lang in ("auto", "unknown") else requested_lang

    clauses: List[Dict[str, Any]] = []
    for idx, (heading, body) in enumerate(split_clauses(text), start=1):
        ctype = classify_clause(body, lang)
        risk = analyze_clause(body, ctype)
        meta = CLAUSE_TYPES.get(ctype, {})
        clauses.append({
            "index": idx,
            "heading": heading or f"Clause {idx}",
            "type": ctype,
            "type_label_en": meta.get("label_en", "General"),
            "type_label_hi": meta.get("label_hi", "सामान्य"),
            "text_preview": body[:240] + ("..." if len(body) > 240 else ""),
            "risk_score": risk["risk_score"],
            "risk_level": risk["risk_level"],
            "findings": risk["findings"],
            "fair_term_en": meta.get("fair_term_en", ""),
            "fair_term_hi": meta.get("fair_term_hi", ""),
        })

    extracted_types = [c["type"] for c in clauses]
    present = set(extracted_types)
    ref_types = set(CLAUSE_TYPES)
    coverage = len(present & ref_types) / max(1, len(ref_types))
    avg_risk = float(np.mean([c["risk_score"] for c in clauses])) if clauses else 0.0
    fairness_index = round(0.6 * (1.0 - avg_risk) + 0.4 * min(1.0, coverage), 3)

    # Contract subgraph over the reference graph topology
    contract_graph = nx.DiGraph()
    for c in clauses:
        contract_graph.add_node(
            c["type"],
            label_en=c["type_label_en"],
            label_hi=c["type_label_hi"],
            risk_score=c["risk_score"],
            risk_level=c["risk_level"],
            node_type="contract",
        )
    for src, tgt, rel in REFERENCE_EDGES:
        if src in contract_graph and tgt in contract_graph:
            dev = round((contract_graph.nodes[src]["risk_score"] + contract_graph.nodes[tgt]["risk_score"]) / 2.0, 3)
            contract_graph.add_edge(src, tgt, relation=rel, deviation=dev)

    subgraph_json = _contract_graph_to_json(contract_graph)

    return {
        "contract_name": name,
        "language": lang,
        "detected_language": detected,
        "clause_count": len(clauses),
        "clauses": clauses,
        "summary": build_summary(clauses, fairness_index),
        "fairness_index": fairness_index,
        "coverage": round(coverage, 3),
        "knowledge_graph": subgraph_json,
    }


def _contract_graph_to_json(sub: nx.DiGraph) -> Dict[str, Any]:
    nodes = [
        {
            "id": n,
            "label_en": d["label_en"],
            "label_hi": d.get("label_hi", ""),
            "risk_score": d.get("risk_score", 0.0),
            "risk_level": d.get("risk_level", "Low"),
            "node_type": d.get("node_type", "contract"),
        }
        for n, d in sub.nodes(data=True)
    ]
    edges = [
        {"source": s, "target": t, "relation": d.get("relation", ""), "deviation": d.get("deviation", 0.0)}
        for s, t, d in sub.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}


def _reference_graph_to_json(G: nx.DiGraph) -> Dict[str, Any]:
    nodes = [
        {
            "id": n,
            "label_en": d["label_en"],
            "label_hi": d.get("label_hi", ""),
            "fair_term_en": d.get("fair_term_en", ""),
            "fair_term_hi": d.get("fair_term_hi", ""),
            "node_type": "reference",
        }
        for n, d in G.nodes(data=True)
    ]
    edges = [{"source": s, "target": t, "relation": d.get("relation", "")} for s, t, d in G.edges(data=True)]
    return {"nodes": nodes, "edges": edges}


# ---------------------------------------------------------------------------
# In-memory history (aggregate risk summary)
# ---------------------------------------------------------------------------
ANALYSIS_HISTORY: List[Dict[str, Any]] = []
LAST_CONTRACT_SUBGRAPH: Optional[Dict[str, Any]] = None


def _record_analysis(result: Dict[str, Any]) -> None:
    global LAST_CONTRACT_SUBGRAPH
    LAST_CONTRACT_SUBGRAPH = result["knowledge_graph"]
    ANALYSIS_HISTORY.append({
        "contract_name": result["contract_name"],
        "language": result["language"],
        "clause_count": result["clause_count"],
        "fairness_index": result["fairness_index"],
        "overall_risk": result["summary"]["overall_risk"],
        "high_count": result["summary"]["high_count"],
        "medium_count": result["summary"]["medium_count"],
        "low_count": result["summary"]["low_count"],
        "flagged_types": [c["type"] for c in result["clauses"] if c["risk_level"] != "Low"],
        "clause_types": [c["type"] for c in result["clauses"]],
    })


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------
class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Full contract text (English or Hindi).")
    language: str = Field("auto", description="'auto' | 'en' | 'hi'")
    contract_name: str = Field("Untitled Contract", max_length=200)


class AnalyzeResponse(BaseModel):
    contract_name: str
    language: str
    detected_language: str
    clause_count: int
    clauses: List[Dict[str, Any]]
    summary: Dict[str, Any]
    fairness_index: float
    coverage: float
    knowledge_graph: Dict[str, Any]


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
REFERENCE_GRAPH = build_reference_graph()

app = FastAPI(
    title="Multilingual Legal Contract Risk Analyzer",
    version="1.0.0",
    description=(
        "Extracts clauses from English/Hindi contracts, classifies them with "
        "sklearn TF-IDF, flags one-sided risky terms against a fair-terms "
        "knowledge graph (NetworkX) and returns a plain-language risk summary."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "service": "Multilingual Legal Contract Risk Analyzer",
        "status": "running",
        "endpoints": [
            "POST /api/analyze",
            "GET  /api/knowledge-graph",
            "GET  /api/risk-summary",
            "GET  /api/health",
        ],
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "nlp_backend": "sklearn TF-IDF (no transformers downloads)",
        "knowledge_graph": "NetworkX",
        "languages": ["en", "hi"],
    }


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    result = analyze_contract(req.text, req.language, req.contract_name)
    _record_analysis(result)
    return result


@app.get("/api/knowledge-graph")
def knowledge_graph():
    return {
        "reference": _reference_graph_to_json(REFERENCE_GRAPH),
        "contract": LAST_CONTRACT_SUBGRAPH,
    }


@app.get("/api/risk-summary")
def risk_summary():
    n = len(ANALYSIS_HISTORY)
    if n == 0:
        return {
            "contracts_analyzed": 0,
            "avg_fairness_index": None,
            "risk_level_counts": {"High": 0, "Medium": 0, "Low": 0},
            "top_flagged_types": [],
            "clause_counts_by_type": {},
            "recent_contracts": [],
        }
    avg_fairness = round(float(np.mean([r["fairness_index"] for r in ANALYSIS_HISTORY])), 3)
    risk_counts = Counter(r["overall_risk"] for r in ANALYSIS_HISTORY)
    flagged_types = Counter(t for r in ANALYSIS_HISTORY for t in r["flagged_types"])
    clause_type_counts = Counter(t for r in ANALYSIS_HISTORY for t in r["clause_types"])
    return {
        "contracts_analyzed": n,
        "avg_fairness_index": avg_fairness,
        "risk_level_counts": {
            "High": risk_counts.get("High", 0),
            "Medium": risk_counts.get("Medium", 0),
            "Low": risk_counts.get("Low", 0),
        },
        "top_flagged_types": [
            {"type": t, "label_en": CLAUSE_TYPES[t]["label_en"], "count": c}
            for t, c in flagged_types.most_common(8)
        ],
        "clause_counts_by_type": {
            "types": [{"type": t, "label_en": CLAUSE_TYPES[t]["label_en"], "count": c}
                      for t, c in clause_type_counts.most_common()]
        },
        "recent_contracts": [
            {"contract_name": r["contract_name"], "language": r["language"],
             "fairness_index": r["fairness_index"], "overall_risk": r["overall_risk"]}
            for r in ANALYSIS_HISTORY[-10:]
        ],
    }
