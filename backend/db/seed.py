"""Deterministic synthetic TrackWise-inspired QMS dataset. Never use production data."""

import asyncio
import os
import random

from sqlalchemy import select, text

from .connection import make_engine, make_session_factory
from .models import (
    Base,
    Document,
    DocumentVersion,
    KnowledgeChunk,
    KnowledgeDocument,
    Organization,
    Project,
    QMSRecord,
    Requirement,
    RequirementLink,
    User,
    ValidationFinding,
)

MODULES = ["Deviation", "CAPA", "Change Control", "Document Control", "Audit"]
RULES = {
    "Deviation": [
        "capture discovery timestamp and affected batch",
        "assign severity and investigation owner",
        "record root cause and disposition",
        "require QA approval before closure",
    ],
    "CAPA": [
        "link CAPA to originating quality event",
        "assign corrective and preventive actions",
        "record target completion date",
        "verify effectiveness before closure",
    ],
    "Change Control": [
        "document proposed change and rationale",
        "assess product and validation impact",
        "obtain cross-functional approval",
        "record implementation evidence",
    ],
    "Document Control": [
        "assign controlled document identifier",
        "maintain revision and effective dates",
        "enforce reviewer approval before release",
        "record superseded versions",
    ],
    "Audit": [
        "record audit scope and evidence",
        "classify observations by severity",
        "assign remediation owner and due date",
        "verify closure evidence",
    ],
}


def requirement_text(module, rule, stage):
    if stage == "URS":
        return f"The QMS shall allow authorized quality personnel to {rule} for {module.lower()} records."
    if stage == "FRS":
        return f"The {module} workflow shall provide fields, status transitions and role checks to {rule}."
    return f"The {module} service shall persist and validate the fields needed to {rule}, with immutable audit events."


async def seed():
    random.seed(42)
    engine = make_engine()
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
    Session = make_session_factory(engine)
    async with Session() as session:
        if (await session.scalar(select(Organization.id).limit(1))) is not None:
            raise RuntimeError("Database already contains organizations; refusing to duplicate seed data")
        org = Organization(name="Apex BioPharma (SYNTHETIC)")
        session.add(org)
        await session.flush()

        roles = ["QA Reviewer", "QA Specialist", "Manufacturing", "Validation", "IT Analyst"]
        users = [
            User(
                organization_id=org.id,
                username=f"synthetic_user_{i:02d}",
                display_name=f"Synthetic User {i:02d}",
                role=roles[i % len(roles)],
            )
            for i in range(1, 31)
        ]
        session.add_all(users)
        await session.flush()

        projects = [
            Project(
                organization_id=org.id,
                code=f"QMS-{i:02d}",
                title=f"{module} Requirements Modernization",
                qms_module=module,
            )
            for i, module in enumerate(MODULES, 1)
        ]
        session.add_all(projects)
        await session.flush()

        for project in projects:
            module = project.qms_module
            docs = {}
            for stage in ["URS", "FRS", "DSD"]:
                d = Document(
                    project_id=project.id,
                    doc_type=stage,
                    title=f"{module} {stage} (Synthetic Draft)",
                )
                session.add(d)
                await session.flush()
                docs[stage] = d

            for j, rule in enumerate(RULES[module], 1):
                reqs = {}
                for stage in ["URS", "FRS", "DSD"]:
                    # Deliberately omit one downstream DSD mapping for validation demonstrations.
                    if module == "Deviation" and j == 4 and stage == "DSD":
                        continue
                    r = Requirement(
                        project_id=project.id,
                        requirement_code=f"{stage}-{project.code}-{j:03d}",
                        stage=stage,
                        text=requirement_text(module, rule, stage),
                        status="DRAFT",
                    )
                    session.add(r)
                    await session.flush()
                    reqs[stage] = r
                if "FRS" in reqs:
                    session.add(
                        RequirementLink(
                            upstream_id=reqs["URS"].id,
                            downstream_id=reqs["FRS"].id,
                        )
                    )
                if "DSD" in reqs:
                    session.add(
                        RequirementLink(
                            upstream_id=reqs["FRS"].id,
                            downstream_id=reqs["DSD"].id,
                        )
                    )
                else:
                    session.add(
                        ValidationFinding(
                            project_id=project.id,
                            requirement_id=reqs["FRS"].id,
                            finding_type="MISSING_DSD_COVERAGE",
                            detail="Intentional synthetic gap: approved FRS must not be assumed implemented.",
                            intentional=True,
                        )
                    )

            for stage, d in docs.items():
                contents = "\n".join(
                    requirement_text(module, r, stage)
                    for idx, r in enumerate(RULES[module], 1)
                    if not (module == "Deviation" and idx == 4 and stage == "DSD")
                )
                session.add(
                    DocumentVersion(
                        document_id=d.id,
                        version=1,
                        content=f"SYNTHETIC DRAFT - NOT APPROVED\n{contents}",
                        status="DRAFT",
                    )
                )

        # Cross-module relationships: deviation -> CAPA -> change control.
        counts = [
            ("Deviation", 100, "DEV"),
            ("CAPA", 60, "CAPA"),
            ("Change Control", 40, "CC"),
            ("Audit", 30, "AUD"),
            ("Training", 100, "TRN"),
        ]
        for module, count, prefix in counts:
            for i in range(1, count + 1):
                related = (
                    f"DEV-2026-{i:03d}"
                    if module == "CAPA"
                    else f"CAPA-2026-{i:03d}"
                    if module == "Change Control"
                    else None
                )
                session.add(
                    QMSRecord(
                        record_code=f"{prefix}-2026-{i:03d}",
                        module=module,
                        title=f"Synthetic {module} case {i:03d}",
                        status=["Open", "In Review", "Closed"][i % 3],
                        owner_id=users[(i - 1) % len(users)].id,
                        related_record_code=related,
                        attributes={
                            "synthetic": True,
                            "severity": ["Minor", "Major", "Critical"][i % 3],
                            "site": "Apex Site A",
                        },
                    )
                )

        # 50 fully synthetic source documents, 10 per module; each has 10 distinct sections.
        sources = []
        for module in MODULES:
            slug = module.upper().replace(" ", "-")
            for idx in range(1, 11):
                category = ["SOP", "URS_REFERENCE", "FRS_REFERENCE", "DSD_REFERENCE", "BUSINESS_RULE"][
                    ((idx - 1) % 5)
                ]
                source = KnowledgeDocument(
                    source_code=f"KB-{slug}-{idx:03d}",
                    title=f"Synthetic {module} {category} Reference {idx}",
                    category=category,
                    module=module,
                )
                session.add(source)
                sources.append((source, module, idx))
        await session.flush()

        # Embeddings are generated from actual text using the configured local model.
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        chunks = []
        for source, module, idx in sources:
            for section in range(1, 11):
                rule = RULES[module][(section - 1) % len(RULES[module])]
                content = (
                    f"SYNTHETIC REFERENCE ONLY. {source.source_code}, section {section}. "
                    f"{module} procedure: authorized personnel must {rule}. "
                    f"For this scenario, maintain an audit trail with actor, timestamp, previous value and new value. "
                    f"The reviewer checks completeness and records an approval decision before progression. "
                    f"Example control {idx}-{section}: capture rationale, evidence reference, and review outcome."
                )
                chunks.append((source.id, section - 1, content))

        vectors = embedder.encode(
            [c[2] for c in chunks], normalize_embeddings=True, batch_size=64
        )
        session.add_all(
            [
                KnowledgeChunk(
                    document_id=doc_id,
                    chunk_index=index,
                    content=content,
                    embedding=vector.tolist(),
                )
                for (doc_id, index, content), vector in zip(chunks, vectors)
            ]
        )
        await session.commit()
    await engine.dispose()
    print(
        "Seeded 30 users, 5 projects, 330 QMS records, 50 reference documents, 500 embedded chunks, 1 intentional traceability gap."
    )


if __name__ == "__main__":
    asyncio.run(seed())
