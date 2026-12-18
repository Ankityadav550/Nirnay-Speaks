const PLAIN_NAMES = {
  hemoglobin: 'hemoglobin',
  hgb: 'hemoglobin',
  glucose: 'blood sugar',
  fasting_glucose: 'fasting blood sugar',
  wbc: 'white blood cell count',
  rbc: 'red blood cell count',
  platelet: 'platelet count',
  platelets: 'platelet count',
  mcv: 'average red blood cell size',
  mch: 'hemoglobin in each red blood cell',
  mchc: 'concentration of hemoglobin in red blood cells',
  rdw: 'variation in red blood cell size',
  creatinine: 'kidney filtering marker',
  egfr: 'kidney filtering estimate',
  alt: 'liver enzyme ALT',
  ast: 'liver enzyme AST',
  bun: 'kidney waste marker',
  hba1c: 'average blood sugar over recent weeks',
  hba1_c: 'average blood sugar over recent weeks'
};

export function normalizeRowStatus(row) {
  const value = Number(row.value);
  const low = row.referenceLow == null ? null : Number(row.referenceLow);
  const high = row.referenceHigh == null ? null : Number(row.referenceHigh);
  if (!Number.isFinite(value) || (!Number.isFinite(low) && !Number.isFinite(high))) {
    const flag = String(row.reportedFlag || '').toLowerCase();
    if (/(high|above|h\b|>)/i.test(flag)) return 'high';
    if (/(low|below|l\b|<)/i.test(flag)) return 'low';
    return 'unknown';
  }
  if (Number.isFinite(low) && value < low) return 'low';
  if (Number.isFinite(high) && value > high) return 'high';
  if (Number.isFinite(low) && Number.isFinite(high) && value >= low && value <= high) return 'normal';
  if (Number.isFinite(low) && value >= low) return 'normal';
  if (Number.isFinite(high) && value <= high) return 'normal';
  return 'unknown';
}

export function formatResultValue(row) {
  if (row.value == null || row.value === '') return 'Not provided';
  return `${row.value}${row.unit ? ` ${row.unit}` : ''}`;
}

export function plainTestName(row) {
  const name = String(row.testName || '').trim();
  const key = name.toLowerCase().replace(/[^a-z0-9]+/g, '_');
  return PLAIN_NAMES[key] || PLAIN_NAMES[name.toLowerCase()] || name;
}

export function buildPatientSummary(report) {
  const rows = (report?.structuredValues || []).filter(row =>
    row && String(row.testName || '').trim() && row.value != null
  );
  if (!rows.length) {
    return {
      overview: ['No confirmed laboratory values are available for this report.'],
      attention: [],
      reassuring: [],
      nextSteps: ['Review the extracted report with your healthcare professional before drawing conclusions.'],
      details: []
    };
  }

  const categorized = rows.map(row => ({ row, status: normalizeRowStatus(row) }));
  const attention = categorized.filter(item => item.status === 'high' || item.status === 'low');
  const reassuring = categorized.filter(item => item.status === 'normal');

  const overview = [];
  overview.push(`Your report contains ${rows.length} confirmed laboratory ${rows.length === 1 ? 'measurement' : 'measurements'}.`);
  if (attention.length) {
    const findings = attention.slice(0, 3).map(({ row, status }) => {
      const direction = status === 'high' ? 'above' : 'below';
      const range = row.referenceRange ? ` the reported range of ${row.referenceRange}` : ' the reported reference range';
      return `${plainTestName(row)} is ${formatResultValue(row)}, ${direction}${range}`;
    });
    overview.push(`${findings.join('; ')}.`);
  } else {
    overview.push("None of the measurements with complete reference ranges is outside the laboratory's supplied bounds.");
  }
  if (reassuring.length) {
    overview.push(`${reassuring.length} ${reassuring.length === 1 ? 'measurement is' : 'measurements are'} within the ranges reported for this laboratory.`);
  }
  overview.push('These findings describe this report only and cannot establish a diagnosis on their own.');

  const nextSteps = [];
  if (attention.length) {
    nextSteps.push('Discuss the results outside the reported ranges with a healthcare professional, especially if they are unexpected or persistent.');
  }
  nextSteps.push('Consider your symptoms and medical history when discussing the results; laboratory ranges do not tell the whole story.');
  nextSteps.push('Seek urgent care for severe symptoms, such as trouble breathing, fainting, chest pain, or major weakness, regardless of this report.');

  return {
    overview,
    attention: attention.slice(0, 4).map(({ row, status }) => ({
      testName: row.testName,
      plainName: plainTestName(row),
      value: formatResultValue(row),
      status,
      referenceRange: row.referenceRange || 'Not reported',
      meaning: status === 'high'
        ? 'This result is above the range supplied by the laboratory.'
        : 'This result is below the range supplied by the laboratory.',
      matter: 'It may be worth checking because the result differs from the laboratory interval. It does not diagnose a condition by itself.',
      next: 'Discuss this result with a healthcare professional and ask whether repeat testing or context is needed.'
    })),
    reassuring: reassuring.slice(0, 5).map(({ row }) => ({
      testName: row.testName,
      value: formatResultValue(row),
      referenceRange: row.referenceRange || 'Reported range',
      plainName: plainTestName(row)
    })),
    nextSteps: nextSteps.slice(0, 3),
    details: categorized.map(({ row, status }) => ({
      testName: row.testName,
      plainName: plainTestName(row),
      value: formatResultValue(row),
      unit: row.unit || '',
      referenceRange: row.referenceRange || 'Not reported',
      status
    }))
  };
}
