"""Generate local credentials before building containers. Requires only Python."""

from pathlib import Path
from secrets import token_hex

template = Path(".env.example").read_text()
for variable in ("POSTGRES_PASSWORD", "DEMO_TOKEN_1", "DEMO_TOKEN_2"):
    template = template.replace(variable + "=\n", variable + "=" + token_hex(24) + "\n")
with Path(".env").open("x") as output:
    output.write(template)
print("Demo configuration created in .env")
