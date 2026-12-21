from src.scraper.base import html_to_text, make_job_fingerprint


def test_html_to_text_strips_tags_and_scripts():
    raw = "<div><h1>ML Engineer</h1><script>alert('x')</script><p>Build   pipelines.</p></div>"
    cleaned = html_to_text(raw)
    assert cleaned == "ML Engineer Build pipelines."


def test_html_to_text_handles_empty_or_none():
    assert html_to_text(None) == ""
    assert html_to_text("") == ""


def test_make_job_fingerprint_is_deterministic_and_case_insensitive():
    fp1 = make_job_fingerprint("remotive", "Senior ML Engineer", "Acme", "https://example.com/1")
    fp2 = make_job_fingerprint("remotive", " senior ml engineer ", "ACME", "https://example.com/1")
    assert fp1 == fp2
    assert len(fp1) == 16

