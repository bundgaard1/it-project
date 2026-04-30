find . -type f -name "*.py" -not -path "./.venv/*" -print0 | sort -z | while IFS= read -r -d '' f; do
  printf '\n===== %s =====\n' "$f"
  cat "$f"
done > all_python_code.txt