import test from 'node:test';
import assert from 'node:assert/strict';

const {
  getEffectiveSupportStatus,
  filterAuditedClaims,
  isSafeHttpUrl,
  formatStage8bMetricValue
} = await import('../src/utils/claimAuditHelpers.js');

test('Stage 8B UI helpers prioritize human overrides while safely filtering statuses and citation errors', () => {
  const claims = [
    {
      claim_id: 'c1',
      claim_text: 'Hemoglobin is low.',
      support_status: 'supported',
      citation_audit_status: 'valid_supporting_citation',
      human_review_status: 'unreviewed'
    },
    {
      claim_id: 'c2',
      claim_text: 'Unverified medical association.',
      support_status: 'unsupported',
      citation_audit_status: 'missing_citation',
      human_review_status: 'unreviewed'
    },
    {
      claim_id: 'c3',
      claim_text: 'Claim re-classified by human.',
      support_status: 'unsupported',
      citation_audit_status: 'invalid_citation',
      human_review_status: 'overridden',
      human_reviewed_status: 'partially_supported'
    }
  ];

  assert.equal(getEffectiveSupportStatus(claims[0]), 'supported');
  assert.equal(getEffectiveSupportStatus(claims[2]), 'partially_supported');

  assert.equal(filterAuditedClaims(claims, { statusFilter: 'supported' }).length, 1);
  assert.equal(filterAuditedClaims(claims, { statusFilter: 'partially_supported' }).length, 1);
  assert.equal(filterAuditedClaims(claims, { statusFilter: 'missing_citation' }).length, 1);
  assert.equal(filterAuditedClaims(claims, { statusFilter: 'invalid_citation' }).length, 1);
  assert.equal(filterAuditedClaims(claims, { search: 're-classified' }).length, 1);

  assert.equal(isSafeHttpUrl('https://medlineplus.gov/lab-tests/hemoglobin-test/'), true);
  assert.equal(isSafeHttpUrl('javascript:alert(1)'), false);
  assert.equal(formatStage8bMetricValue(0.8421), '84.2%');
  assert.equal(formatStage8bMetricValue(0.75123, true), '0.751');
  assert.equal(formatStage8bMetricValue(null), 'N/A');
});
