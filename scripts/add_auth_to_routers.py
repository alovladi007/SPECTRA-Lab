#!/usr/bin/env python3
"""
Script to automatically add authentication/authorization to all API router endpoints.

This script adds:
1. Authentication dependencies to all endpoints
2. Organization-level data filtering
3. Role-based access control
"""

import re
import sys
from pathlib import Path

# Permission levels for different HTTP methods
PERMISSION_MAP = {
    "GET": "get_current_user",  # All authenticated users can read
    "POST": "require_engineer_or_above",  # Engineers+ can create
    "PUT": "require_engineer_or_above",  # Engineers+ can update
    "PATCH": "require_engineer_or_above",  # Engineers+ can update
    "DELETE": "require_admin",  # Only admins can delete
}

def add_auth_imports(file_content: str) -> str:
    """Add authentication imports if not present."""
    auth_imports = """from db.deps import (
    get_db,
    get_current_user,
    get_org_session,
    require_admin,
    require_engineer_or_above,
    require_technician_or_above,
    OrgSession,
)
from db.models import User"""

    # Check if already imported
    if "from db.deps import" in file_content and "get_current_user" in file_content:
        print("  ✓ Auth imports already present")
        return file_content

    # Find the db.deps import and replace/extend it
    if "from db.deps import get_db" in file_content:
        file_content = file_content.replace(
            "from db.deps import get_db",
            auth_imports
        )
        print("  ✓ Added auth imports")
    else:
        # Add after sys.path imports
        pattern = r"(sys\.path\.insert.*?\n)"
        replacement = r"\1\n" + auth_imports + "\n"
        file_content = re.sub(pattern, replacement, file_content)
        print("  ✓ Added auth imports")

    return file_content

def add_auth_to_endpoint(endpoint_code: str, http_method: str) -> str:
    """Add authentication dependency to a single endpoint."""

    # Skip if already has auth
    if "current_user:" in endpoint_code or "current_user =" in endpoint_code:
        return endpoint_code

    # Determine the auth dependency to use
    auth_dep = PERMISSION_MAP.get(http_method, "get_current_user")

    # Find the function signature
    func_pattern = r"(def \w+\([^)]*?)(\n    db: Session = Depends\(get_db\),)"

    # Add current_user parameter before db parameter
    auth_param = f"\n    current_user: User = Depends({auth_dep}),"

    # Replace
    modified = re.sub(
        func_pattern,
        r"\1" + auth_param + r"\2",
        endpoint_code
    )

    # If db: Session is the first parameter, add after other params
    if modified == endpoint_code:
        # Try alternative pattern where db is first
        func_pattern2 = r"(def \w+\(\n    )"
        modified = re.sub(
            func_pattern2,
            r"\1" + f"current_user: User = Depends({auth_dep}),\n    ",
            endpoint_code
        )

    return modified

def add_org_filtering(endpoint_code: str) -> str:
    """Add organization-level filtering to queries."""

    # Pattern for queries that filter by org_id parameter
    # Replace: if org_id: filters.append(Model.org_id == org_id)
    # With: filters.append(Model.org_id == current_user.organization_id)

    # Remove org_id from function parameters
    endpoint_code = re.sub(
        r"\n    org_id: Optional\[UUID\] = None,",
        "",
        endpoint_code
    )

    # Update filter logic
    endpoint_code = re.sub(
        r"if org_id:\n\s+filters\.append\((\w+)\.org_id == org_id\)",
        r"filters.append(\1.org_id == current_user.organization_id)",
        endpoint_code
    )

    # For direct queries: replace org_id parameter with current_user.organization_id
    endpoint_code = re.sub(
        r"filter\((\w+)\.org_id == org_id\)",
        r"filter(\1.org_id == current_user.organization_id)",
        endpoint_code
    )

    return endpoint_code

def process_router_file(file_path: Path) -> None:
    """Process a single router file."""
    print(f"\nProcessing: {file_path}")

    # Read file
    content = file_path.read_text()
    original_content = content

    # Add imports
    content = add_auth_imports(content)

    # Find all endpoints
    endpoint_pattern = r"(@router\.(get|post|put|patch|delete)\([^)]+\)[^\n]*\ndef [^:]+:.*?)(?=\n@router\.|$)"
    endpoints = list(re.finditer(endpoint_pattern, content, re.DOTALL))

    print(f"  Found {len(endpoints)} endpoints")

    # Process each endpoint
    modified_count = 0
    for match in endpoints:
        endpoint_code = match.group(0)
        http_method = match.group(2).upper()

        # Add auth
        modified_endpoint = add_auth_to_endpoint(endpoint_code, http_method)

        # Add org filtering
        modified_endpoint = add_org_filtering(modified_endpoint)

        if modified_endpoint != endpoint_code:
            content = content.replace(endpoint_code, modified_endpoint)
            modified_count += 1

    print(f"  ✓ Modified {modified_count} endpoints")

    # Write back if changed
    if content != original_content:
        file_path.write_text(content)
        print(f"  ✓ File updated")
    else:
        print(f"  - No changes needed")

def main():
    # Find all router files
    routers_dir = Path("/home/user/SPECTRA-Lab/services/analysis/app/routers")

    if not routers_dir.exists():
        print(f"Error: Routers directory not found: {routers_dir}")
        sys.exit(1)

    router_files = list(routers_dir.glob("*.py"))
    router_files = [f for f in router_files if f.name != "__init__.py"]

    print(f"Found {len(router_files)} router files")

    for router_file in router_files:
        try:
            process_router_file(router_file)
        except Exception as e:
            print(f"  ✗ Error processing {router_file}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "="*60)
    print("✓ Authentication update complete!")
    print("="*60)

if __name__ == "__main__":
    main()
