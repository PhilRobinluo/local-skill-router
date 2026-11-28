---
name: api-contract-auditor
description: >
  Audit REST and GraphQL OpenAPI schemas for breaking changes, missing pagination,
  inconsistent error envelopes, and backwards-incompatible response fields before release.
---

# API Contract Auditor

## Checklist
1. Diff current OpenAPI spec against main branch.
2. Flag removed fields, narrowed enums, or changed HTTP status codes.
3. Verify error responses follow RFC 9457 Problem Details.
