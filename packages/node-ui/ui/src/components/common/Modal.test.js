// This file is originally part of Fed-BioMed
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import Modal from './Modal';

jest.mock('@elastic/eui', () => ({
  EuiHorizontalRule: () => null,
}));

test('closes the modal and notifies its parent when close is clicked', async () => {
  const user = userEvent.setup();
  const onModalClose = jest.fn();

  render(
    <Modal show onModalClose={onModalClose}>
      Dataset saved
    </Modal>
  );

  expect(screen.getByText('Dataset saved')).toBeVisible();

  await user.click(screen.getByText('X'));

  expect(onModalClose).toHaveBeenCalledTimes(1);
  expect(screen.getByText('Dataset saved')).not.toBeVisible();
});
