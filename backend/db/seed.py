"""Seed a NEW PostgreSQL + pgvector database with fictional QMS data.

Run from repository root: python -m backend.db.seed
Preview without database or model dependencies: python -m backend.db.seed --dry-run
"""
import argparse
import asyncio
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .seed_data import CATEGORIES, CONTROLS, EMBEDDING_MODEL, GUIDANCE, knowledge_chunks

STAGES = ("URS", "FRS", "DSD")
RECORD_COUNTS = {"Deviation": 100, "CAPA": 60, "Change Control": 40,
                 "Document Control": 100, "Audit": 30}
PREFIX = {"Deviation": "DEV", "CAPA": "CAPA", "Change Control": "CC",
          "Document Control": "DOC", "Audit": "AUD"}
BASE_TIME = datetime(2026, 1, 1, tzinfo=timezone.utc)
# Three known defects in the relational draft corpus; KB contains clean examples.
MISSING = ("Deviation", 4, "DSD")
CONFLICT = ("Change Control", 3, "DSD")
ORPHAN = ("CAPA", 6, "DSD")


def requirement_specs(module, project_code):
    """Yield (stage, number, code, text, upstream_code) for a project."""
    for number, control in enumerate(CONTROLS[module], 1):
        for stage in STAGES:
            if (module, number, stage) == MISSING:
                continue
            body = getattr(control, stage.lower())
            if (module, number, stage) == CONFLICT:
                body = ("The change transition shall permit implementation immediately "
                        "after technical approval, even when the QA decision is pending.")
            code = f"{stage}-{project_code}-{number:03d}"
            parent = None if stage == "URS" else f"{STAGES[STAGES.index(stage)-1]}-{project_code}-{number:03d}"
            yield stage, number, code, body, parent
    if module == "CAPA":
        yield ("DSD", 6, f"DSD-{project_code}-006",
               "The CAPA dashboard shall automatically send a daily summary to an external address entered by any visitor.", None)


def plan():
    """Construct all fixtures and assert basic coverage invariants."""
    projects = []
    sources = []
    for idx, module in enumerate(CONTROLS, 1):
        code = f"QMS-{idx:02d}"
        specs = list(requirement_specs(module, code))
        ids = {r[2] for r in specs}
        assert len(ids) == len(specs)
        assert all(r[4] is None or r[4] in ids for r in specs)
        projects.append((module, code, specs))
        for category in CATEGORIES:
            chunks = list(knowledge_chunks(module, category))
            basis = sorted({key for control in CONTROLS[module] for key in control.basis})
            sources.append((module, category, chunks, basis))
    counts = Counter(stage for _, _, specs in projects for stage, *_ in specs)
    assert counts == {"URS": 25, "FRS": 25, "DSD": 25}
    assert sum(r[4] is not None for _, _, specs in projects for r in specs) == 49
    assert sum(len(chunks) for _, _, chunks, _ in sources) == 125
    assert sum(RECORD_COUNTS.values()) == 330
    return projects, sources, counts


def status_for(module, stage):
    # Only Document Control has a fully approved chain. Other DSDs are drafts.
    return "APPROVED" if stage in ("URS", "FRS") or module == "Document Control" else "DRAFT"


def record_attributes(module, number, status):
    start = date(2026, 1, 1) + timedelta(days=number)
    attributes = {"synthetic": True, "site": "Apex Site A",
                  "opened_on": start.isoformat()}
    if module == "Deviation":
        attributes.update(batch_id=f"BATCH-{number:04d}", severity=("Minor", "Major", "Critical")[number % 3],
                          event_type=("Process excursion", "Documentation discrepancy", "Equipment issue")[number % 3])
        if status == "Closed":
            attributes.update(disposition="QA-reviewed fictional disposition", qa_reviewed=True)
    elif module == "CAPA":
        attributes.update(action_type=("Corrective", "Preventive")[number % 2],
                          target_date=(start + timedelta(days=30)).isoformat(),
                          effectiveness_verified=status == "Closed")
    elif module == "Change Control":
        attributes.update(change_type=("Process", "Equipment", "Document")[number % 3],
                          impact_reviewed=status != "Draft", qa_approved=status == "Closed")
    elif module == "Document Control":
        attributes.update(revision=1 + number % 3, document_kind=("SOP", "Work Instruction", "Form")[number % 3],
                          effective=status == "Effective")
    else:
        attributes.update(scope=("Manufacturing", "Quality Systems", "Documentation")[number % 3],
                          follow_up_required=status != "Closed")
    return attributes


async def seed(projects, sources):
    from dotenv import load_dotenv
    from sqlalchemy import select, text
    from .connection import make_engine, make_session_factory
    from .models import (Base, Organization, User, Project, Document, DocumentVersion,
                         Requirement, RequirementLink, ValidationFinding, Approval,
                         QMSRecord, KnowledgeDocument, KnowledgeChunk, EMBEDDING_DIM)

    # Explicit path, independent of launching shell's cwd. Environment wins.
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    engine = make_engine()
    try:
        # Non-destructive setup, not a migration mechanism.
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(Base.metadata.create_all)

        Session = make_session_factory(engine)
        # Check before loading embeddings, and recheck under lock during writes.
        async with Session() as session:
            for table in Base.metadata.sorted_tables:
                if (await session.execute(select(table).limit(1))).first() is not None:
                    raise RuntimeError("Seed requires empty TRACKSPACE tables; no existing data was replaced.")

        from sentence_transformers import SentenceTransformer
        import math
        print(f"Loading embedding model: {EMBEDDING_MODEL}", flush=True)
        embedder = await asyncio.to_thread(SentenceTransformer, EMBEDDING_MODEL)
        all_text = [body for _, _, chunks, _ in sources for _, body in chunks]
        vectors = await asyncio.to_thread(embedder.encode, all_text,
                                          normalize_embeddings=True, batch_size=32,
                                          show_progress_bar=True)
        if len(vectors) != len(all_text):
            raise RuntimeError("Embedding count mismatch")
        vectors = [v.tolist() for v in vectors]
        if any(len(v) != EMBEDDING_DIM or not all(math.isfinite(x) for x in v)
               for v in vectors):
            raise RuntimeError("Invalid embedding dimension or non-finite value")
        if any(abs(math.sqrt(sum(x*x for x in v)) - 1) > 1e-4 for v in vectors):
            raise RuntimeError("Expected normalized vectors")
        vector_iter = iter(vectors)

        async with Session.begin() as session:
            # Lock seed execution within this database. Not a lock on unrelated clients.
            await session.execute(text("SELECT pg_advisory_xact_lock(714202601)"))
            for table in Base.metadata.sorted_tables:
                if (await session.execute(select(table).limit(1))).first() is not None:
                    raise RuntimeError("Seed requires empty TRACKSPACE tables.")

            org = Organization(name="Apex BioPharma (SYNTHETIC)")
            session.add(org)
            await session.flush()
            roles = ("QA Reviewer", "QA Specialist", "Manufacturing", "Validation", "IT Analyst")
            users = [User(organization_id=org.id, username=f"synthetic_user_{i:02d}",
                          display_name=f"Synthetic User {i:02d}", role=roles[(i-1) % len(roles)])
                     for i in range(1, 31)]
            session.add_all(users)
            await session.flush()
            reviewers = [u for u in users if u.role == "QA Reviewer"]
            for idx, (module, code, specs) in enumerate(projects):
                project = Project(organization_id=org.id, code=code,
                                  title=f"{module} Requirements Modernization", qms_module=module)
                session.add(project)
                await session.flush()

                versions = {}
                for offset, stage in enumerate(STAGES):
                    status = status_for(module, stage)
                    doc = Document(project_id=project.id, doc_type=stage,
                                   title=f"{module} {stage} (Synthetic)", current_version=1)
                    session.add(doc)
                    await session.flush()
                    content = "\n".join(f"{req_code}: {body}" for s, _, req_code, body, _ in specs if s == stage)
                    created = BASE_TIME + timedelta(days=offset * 2)
                    version = DocumentVersion(document_id=doc.id, version=1,
                                              content="SYNTHETIC DEMONSTRATION — NOT REGULATORY EVIDENCE\n" + content,
                                              status=status, created_at=created)
                    session.add(version)
                    await session.flush()
                    versions[stage] = version
                    if status == "APPROVED":
                        session.add(Approval(document_version_id=version.id,
                                             reviewer_id=reviewers[idx].id,
                                             decision="APPROVED",
                                             comment="Fictional review outcome for demonstration only.",
                                             decided_at=created + timedelta(days=1)))

                reqs = {}
                for stage, _, req_code, body, _ in specs:
                    req = Requirement(project_id=project.id, document_version_id=versions[stage].id,
                                      requirement_code=req_code, stage=stage, text=body,
                                      status=status_for(module, stage))
                    session.add(req)
                    reqs[req_code] = req
                await session.flush()
                for _, _, req_code, _, parent in specs:
                    if parent:
                        session.add(RequirementLink(upstream_id=reqs[parent].id,
                                                    downstream_id=reqs[req_code].id))
                # Expected labels for testing the validator; never expose as RAG evidence.
                defects = {
                    "Deviation": ("FRS", 4, "MISSING_DSD_COVERAGE",
                                  "No design requirement covers the QA closure functional requirement."),
                    "CAPA": ("DSD", 6, "ORPHAN_REQUIREMENT",
                             "Design adds an external summary behavior without a parent functional requirement."),
                    "Change Control": ("DSD", 3, "CONFLICT",
                                       "Design permits implementation before QA approval, contrary to its FRS."),
                }
                if module in defects:
                    stage, number, finding, detail = defects[module]
                    session.add(ValidationFinding(project_id=project.id,
                                                  requirement_id=reqs[f"{stage}-{code}-{number:03d}"].id,
                                                  finding_type=finding, detail=detail, intentional=True))

            for module, count in RECORD_COUNTS.items():
                prefix = PREFIX[module]
                role = "Manufacturing" if module == "Deviation" else "QA Specialist"
                owners = [u for u in users if u.role == role]
                statuses = {
                    "Deviation": ("Open", "In Review", "Closed"),
                    "CAPA": ("Open", "Effectiveness Review", "Closed"),
                    "Change Control": ("Draft", "In Review", "Closed"),
                    "Document Control": ("Draft", "In Review", "Effective"),
                    "Audit": ("Planned", "In Progress", "Closed"),
                }[module]
                for n in range(1, count + 1):
                    related = (f"DEV-2026-{n:03d}" if module == "CAPA" else
                               f"CAPA-2026-{n:03d}" if module == "Change Control" else None)
                    status = statuses[(n-1) % len(statuses)]
                    session.add(QMSRecord(record_code=f"{prefix}-2026-{n:03d}",
                                          module=module, title=f"Synthetic {module} case {n:03d}",
                                          status=status, owner_id=owners[(n-1) % len(owners)].id,
                                          related_record_code=related,
                                          attributes=record_attributes(module, n, status)))

            for module, category, chunks, basis in sources:
                doc = KnowledgeDocument(
                    source_code=f"KB-{PREFIX[module]}-{category}-001",
                    title=f"Synthetic {module} {category} collection",
                    category=category, module=module, version="1.0", synthetic=True,
                    organization_id=org.id, regulatory_basis=[GUIDANCE[k] for k in basis],
                    embedding_model=EMBEDDING_MODEL, embedding_normalized=True,
                )
                session.add(doc)
                await session.flush()
                for index, (title, body) in enumerate(chunks):
                    session.add(KnowledgeChunk(document_id=doc.id, chunk_index=index,
                                               section_title=title, content=body,
                                               embedding=next(vector_iter)))
            # Session.begin commits only after every insert succeeds.
        print("Seed committed successfully.")
    finally:
        await engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate fixture plan without DB access or downloading embeddings")
    args = parser.parse_args()
    projects, sources, counts = plan()
    print(f"Seed plan: 1 organization, 30 users, {len(projects)} projects, "
          f"15 documents, 15 versions, {sum(counts.values())} requirements "
          f"({dict(counts)}), 49 links, 11 approvals, "
          f"{sum(RECORD_COUNTS.values())} QMS records, {len(sources)} KB documents, "
          f"{sum(len(chunks) for _, _, chunks, _ in sources)} chunks, 3 intentional findings.")
    if args.dry_run:
        print("Dry-run passed; no database changes.")
    else:
        asyncio.run(seed(projects, sources))


if __name__ == "__main__":
    main()
