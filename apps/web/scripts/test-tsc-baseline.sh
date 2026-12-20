#!/usr/bin/env bash
# Test in a throwaway web directory so the real baseline and tsbuildinfo stay intact.
set -euo pipefail
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
mkdir -p "$root/scripts" "$root/bin"
cp "$(dirname "$0")/check-tsc-baseline.sh" "$root/scripts/"
printf '2\n' > "$root/tsc-baseline.txt"
cat > "$root/bin/npx" <<'STUB'
#!/usr/bin/env bash
for ((i=0; i<errors; i++)); do
  echo "fixture.ts(1,1): error TS2322: fixture diagnostic"
done
exit "$code"
STUB
chmod +x "$root/bin/npx"
export PATH="$root/bin:$PATH"
check_result() {
  local actual=0
  code=$1 errors=$2 bash "$root/scripts/check-tsc-baseline.sh" >"$root/log" 2>&1 || actual=$?
  if [[ $actual != "$3" ]]; then
    cat "$root/log" >&2
    echo "Compiler status $1 with $2 diagnostics returned $actual, expected $3" >&2
    exit 1
  fi
}
check_result 0 0 0
check_result 1 1 0
check_result 2 2 0
check_result 2 3 1
check_result 0 1 2
check_result 1 0 2
check_result 127 0 2
check_result 137 0 2
check_result 134 1 2
printf 'invalid\n' > "$root/tsc-baseline.txt"
check_result 0 0 2
echo "TypeScript baseline guard passed 10 cases"
