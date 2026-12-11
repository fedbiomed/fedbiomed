// This file is originally part of Fed-BioMed
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import NavItem from './NavItem';

const TestIcon = () => <span aria-hidden="true" />;

const renderNavItem = (action) => {
  render(
    <MemoryRouter initialEntries={['/']}>
      <NavItem
        path="/datasets"
        label="Datasets"
        icon={TestIcon}
        active={false}
        action={action}
      />
      <Routes>
        <Route path="/" element={<p>Home page</p>} />
        <Route path="/datasets" element={<p>Dataset page</p>} />
      </Routes>
    </MemoryRouter>
  );
};

test('navigates to its link and calls its action', async () => {
  const user = userEvent.setup();
  const action = jest.fn();
  renderNavItem(action);

  await user.click(screen.getByRole('link', { name: 'Datasets' }));

  expect(await screen.findByText('Dataset page')).toBeInTheDocument();
  expect(action).toHaveBeenCalledTimes(1);
});

test('navigates when the menu item has no action', async () => {
  const user = userEvent.setup();
  renderNavItem(null);

  await user.click(screen.getByRole('link', { name: 'Datasets' }));

  expect(await screen.findByText('Dataset page')).toBeInTheDocument();
});
