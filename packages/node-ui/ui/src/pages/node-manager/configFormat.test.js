// This file is originally part of Fed-BioMed
// SPDX-License-Identifier: Apache-2.0

import { formatValue, labelFor } from './configFormat';

test('formats config keys as readable labels', () => {
  expect(labelFor('minimum_samples')).toBe('Minimum Samples');
});

test.each([
  [true, 'True'],
  [false, 'False'],
  ['', '(empty)'],
  [null, '(empty)'],
  [undefined, '(empty)'],
  [0, '0'],
  [12, '12'],
])('formats config value %p as %s', (value, expected) => {
  expect(formatValue(value)).toBe(expected);
});
