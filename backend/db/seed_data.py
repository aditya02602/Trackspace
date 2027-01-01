"""Original fictional QMS controls for demonstration, not official FDA text.

Public guidance URLs are thematic references, not proof of applicability or
compliance. Workflow details, thresholds and design choices are fictional.
"""
from dataclasses import dataclass

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GUIDANCE = {
    "Q10": {
        "title": "Q10 Pharmaceutical Quality System",
        "date": "2009-04",
        "url": "https://www.fda.gov/regulatory-information/search-fda-guidance-documents/q10-pharmaceutical-quality-system",
        "kind": "FDA_GUIDANCE",
    },
    "PART11": {
        "title": "Part 11, Electronic Records; Electronic Signatures - Scope and Application",
        "date": "2003-08",
        "url": "https://www.fda.gov/regulatory-information/search-fda-guidance-documents/part-11-electronic-records-electronic-signatures-scope-and-application",
        "kind": "FDA_GUIDANCE",
    },
    "DI": {
        "title": "Data Integrity and Compliance With Drug CGMP: Questions and Answers",
        "date": "2018-12",
        "url": "https://www.fda.gov/regulatory-information/search-fda-guidance-documents/data-integrity-and-compliance-drug-cgmp-questions-and-answers",
        "kind": "FDA_GUIDANCE",
    },
}

@dataclass(frozen=True)
class Control:
    title: str
    urs: str
    frs: str
    dsd: str
    test: str
    basis: tuple[str, ...]

# Every entry is a specific design scenario for a fictional drug manufacturer.
CONTROLS = {
    "Deviation": [
        Control("Event capture",
            "Manufacturing personnel shall record deviations with enough information to identify the affected product and event.",
            "The deviation form shall require discovery time, batch identifier, description and reporter before submission.",
            "The submission service shall validate required fields, assign a unique event ID and store the authenticated reporter and UTC creation time in one transaction.",
            "Submit a record without a batch identifier; submission is rejected. Submit a complete record; the event ID and reporter are retained.", ("Q10", "DI")),
        Control("Classification and assignment",
            "QA shall classify deviations by risk and assign investigation ownership.",
            "The triage screen shall offer Minor, Major and Critical classifications and require an assigned investigator and rationale.",
            "The triage endpoint shall enforce QA access, validate severity against an enum and persist the assignment and rationale.",
            "A non-QA user cannot triage; a QA user cannot save a classification without an investigator.", ("Q10",)),
        Control("Investigation evidence",
            "Investigators shall document causes, affected scope and supporting investigation evidence.",
            "The investigation workflow shall capture root-cause rationale, batch impact and at least one evidence reference before QA review.",
            "The review transition shall check investigation fields and evidence references against stored records in the same project.",
            "Attempt review without evidence, then with a valid evidence reference; only the second attempt advances.", ("Q10", "DI")),
        Control("QA closure",
            "QA shall review investigation conclusions and disposition before a deviation is closed.",
            "The workflow shall allow only an authorized QA reviewer to close a deviation after recording a disposition and approval decision.",
            "The closure service shall check reviewer authorization and required disposition, then persist the decision and status atomically.",
            "Attempt closure as an investigator or without a disposition; verify denial and unchanged status.", ("Q10", "PART11")),
        Control("Deviation audit history",
            "Quality personnel shall be able to reconstruct changes to a deviation record.",
            "The history view shall display actor, event time, changed fields, old and new values, and correction rationale where supplied.",
            "The update service shall append an audit event in the record transaction and deny routine users update or delete access to event rows.",
            "Edit a severity and inspect history; verify actor and previous value remain available.", ("DI", "PART11")),
    ],
    "CAPA": [
        Control("Originating event",
            "Quality personnel shall associate corrective actions with the quality events that prompted them.",
            "CAPA creation shall require at least one valid originating event reference.",
            "A foreign-key-backed association table shall connect CAPA and event records, and the service shall reject cross-organization references.",
            "Create a CAPA with a nonexistent or unauthorized event; verify rejection.", ("Q10",)),
        Control("Action planning",
            "CAPA owners shall define actions, accountability and completion expectations.",
            "Each action shall include its description, responsible owner, target date and action type.",
            "A CAPA action table shall store action type, owner and due date; the plan submission service shall require all fields.",
            "Submit an action without an owner; verify the plan stays in Draft.", ("Q10",)),
        Control("Effectiveness verification",
            "QA shall assess whether completed actions address the originating issue.",
            "The CAPA workflow shall require documented effectiveness criteria, evidence and reviewer conclusion before closure.",
            "The close transition shall require a completed effectiveness review linked to the current action-plan version.",
            "Close a CAPA with actions completed but no effectiveness review; verify rejection.", ("Q10",)),
        Control("Due-date changes",
            "CAPA owners shall retain accountability when action deadlines change.",
            "An extension request shall capture the prior date, proposed date, reason and QA decision.",
            "The schedule service shall update the target date only for an approved request and append a before-and-after event.",
            "Reject an extension and verify the original deadline remains unchanged.", ("Q10", "DI")),
        Control("Quality trends",
            "Quality management shall review recurring CAPA issues and overdue actions.",
            "The dashboard shall filter open and closed CAPAs by source, action status, owner and due-date range.",
            "The reporting query shall use organization-scoped joins and calculate overdue status against the current UTC date.",
            "Filter for overdue open actions and verify completed actions and other organizations are excluded.", ("Q10",)),
    ],
    "Change Control": [
        Control("Change proposal",
            "Authorized users shall document the reason and scope of proposed changes.",
            "A proposal shall include affected process, current state, proposed state and rationale.",
            "The proposal service shall persist a versioned change request and validate required proposal fields.",
            "Submit a proposal without the proposed state; verify rejection.", ("Q10",)),
        Control("Impact assessment",
            "Quality and technical specialists shall evaluate a proposed change before implementation.",
            "The assessment shall record product, process and validation impact with mitigation decisions.",
            "The assessment service shall store structured impact entries linked to the current change version.",
            "Revise the change scope and verify the prior assessment remains tied to its original version.", ("Q10",)),
        Control("Pre-implementation approval",
            "A proposed change shall receive designated review before implementation begins.",
            "The implementation transition shall remain disabled until the required QA and technical decisions are approved.",
            "The transition service shall check both approval decisions for the active change version inside the status update transaction.",
            "Approve only the technical review and verify implementation stays blocked.", ("Q10", "PART11")),
        Control("Implementation evidence",
            "The change owner shall document the activities performed and their supporting evidence.",
            "The implementation screen shall require completion evidence for each planned task.",
            "Each task completion shall persist an evidence reference and completion timestamp before advancing.",
            "Complete one task without evidence; verify final review is unavailable.", ("Q10", "DI")),
        Control("Post-change review",
            "QA shall evaluate whether the change achieved its intended objective.",
            "Closure shall require a documented outcome comparison and any follow-up actions.",
            "The closure service shall validate the outcome summary and require a reviewer decision before final status.",
            "Attempt closure with no outcome summary; verify the request remains under review.", ("Q10",)),
    ],
    "Document Control": [
        Control("Document identification",
            "Controlled documents shall have stable identities and identifiable revisions.",
            "Document creation shall assign an identifier; revisions shall display their version and current lifecycle status.",
            "A document master and version table shall enforce unique document-version pairs.",
            "Create two revisions and verify distinct versions share a master identifier.", ("DI",)),
        Control("Review and release",
            "Only reviewed documents shall be released for operational use.",
            "Release shall require an authorized reviewer decision and an effective date.",
            "The release service shall verify the approved revision and effective date before updating the active-version pointer.",
            "Attempt release of a draft; verify it remains unavailable for operational use.", ("PART11", "DI")),
        Control("Superseded revisions",
            "Users shall distinguish current instructions from historical revisions.",
            "The document search shall default to the effective revision and mark older versions as superseded.",
            "The repository query shall filter by active version for routine use and expose historical versions only through authorized history queries.",
            "Release a new revision and verify standard search returns only the new effective version.", ("DI",)),
        Control("Access control",
            "Controlled document content shall be protected from unauthorized changes.",
            "Only assigned authors shall edit drafts; only designated reviewers shall approve them.",
            "Server-side authorization shall enforce role and organization checks on revision and approval endpoints.",
            "Attempt to edit another organization's draft; verify denial.", ("PART11", "DI")),
        Control("Review attribution",
            "Review decisions shall remain attributable to their reviewers and document revisions.",
            "The decision record shall show reviewer, time, outcome and reviewed version.",
            "The approval service shall obtain reviewer identity from authentication and persist a version-specific decision with server time.",
            "Approve revision one, create revision two and verify the prior approval does not authorize revision two.", ("PART11", "DI")),
    ],
    "Audit": [
        Control("Audit planning",
            "The quality team shall document audit scope and assigned responsibility.",
            "Audit creation shall require a scope statement, planned date and assigned auditor.",
            "The scheduling service shall validate inputs and persist the planning record.",
            "Submit without audit scope; verify the audit is not scheduled.", ("Q10",)),
        Control("Observation evidence",
            "Auditors shall retain sufficient evidence to support observations.",
            "An observation shall capture description, evidence reference and risk classification.",
            "The observation service shall validate classifications and link evidence to the audit record.",
            "Add an observation with no evidence reference; verify submission is blocked.", ("DI",)),
        Control("Remediation tracking",
            "Audit owners shall assign remediation responsibilities for observations.",
            "A remediation task shall identify its observation, accountable owner and target date.",
            "The task table shall enforce an observation foreign key and required owner and deadline fields.",
            "Create a task for an invalid observation; verify rejection.", ("Q10",)),
        Control("Follow-up verification",
            "Quality reviewers shall verify evidence that remediation has been completed.",
            "Observation closure shall require a verification result and evidence reference.",
            "The closure endpoint shall check reviewer authorization and completed verification before changing observation status.",
            "Attempt closure without verification and verify the observation stays open.", ("Q10", "DI")),
        Control("Audit reporting",
            "Quality management shall review outstanding observations by risk and responsibility.",
            "The audit summary shall show open observations, risk, assigned owner and target date.",
            "The report service shall query organization-scoped observations and use explicit status and risk filters.",
            "Check the summary contains open observations and excludes closed observations when the open filter is selected.", ("Q10",)),
    ],
}

CATEGORIES = ("SOP", "URS_REFERENCE", "FRS_REFERENCE", "DSD_REFERENCE", "TEST_REFERENCE")

def knowledge_chunks(module: str, category: str):
    """One independently meaningful section per fictional control."""
    for control in CONTROLS[module]:
        body = {
            "SOP": ("Fictional operating procedure: " + control.urs + " The procedure uses the following workflow: " + control.frs),
            "URS_REFERENCE": ("Example user requirement: " + control.urs),
            "FRS_REFERENCE": ("Example functional specification: " + control.frs),
            "DSD_REFERENCE": ("Example design specification: " + control.dsd),
            "TEST_REFERENCE": ("Example verification scenario: " + control.test),
        }[category]
        yield control.title, f"SYNTHETIC REFERENCE ONLY — {module}: {control.title}. {body}"
