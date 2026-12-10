# Security and privacy policy

## Patient privacy is the priority

This project uses three private clinical cases. The raw images, derived
volumes, film photographs, biopsy markers and any rendering that contains the
private MRI are **not** part of this repository and must never be committed.

If you believe that protected health information (PHI) has been committed:

1. Do **not** open a public issue and do **not** quote the content.
2. Contact the author, Sajjad Rahmani (rahmani.sajjad.dev@gmail.com).
3. Include the file path and the commit hash, and nothing else.
4. If the repository is public, treat the exposure as urgent: history rewriting
   (for example `git filter-repo`) and a force-push may be required. Deleting
   the file in a new commit is not sufficient because history keeps it.

The private case is identifiable: the patient name is printed on the film
panels, and the 1 mm T1 volume reconstructs a recognisable face. Treat any
derived rendering as PHI unless it has been explicitly de-identified.

Before a push, run `python3 scripts/check_repo.py`. The scan uses structural
rules by default. To add a targeted name/ID scan without writing the identifier
into this public file, set a private environment variable:

```bash
export BTS_PHI_BLOCKLIST="LASTNAME,FIRSTNAME,HOSPITAL_ID"
python3 scripts/check_repo.py
```

## Reporting a software vulnerability

Please email the author with:

- the affected version or commit,
- a minimal reproduction,
- the impact you believe it has.

You will receive an acknowledgement within five working days. Please allow a
reasonable window before public disclosure.

## Scope

This is research software, not a medical device. It is not validated for
clinical use and must not be used for diagnosis or treatment decisions.
