// This file is originally part of Fed-BioMed
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from '@testing-library/react';
import { Provider } from 'react-redux';
import { legacy_createStore as createStore } from 'redux';
import UserInfo from './UserInfo';

jest.mock('@elastic/eui', () => ({
  EuiDescriptionList: ({ listItems }) => (
    <ul>
      {listItems.map(({ title, description }) => (
        <li key={title}>
          {title}: {description}
        </li>
      ))}
    </ul>
  ),
}));

const renderUserInfo = (auth) => {
  const store = createStore((state = { auth }) => state);
  return render(
    <Provider store={store}>
      <UserInfo />
    </Provider>
  );
};

test('renders profile values from Redux state', () => {
  renderUserInfo({
    role: 'Researcher',
    user_name: 'Ada',
    user_surname: 'Lovelace',
    email: 'ada@example.org',
  });

  expect(screen.getByText('Role: Researcher')).toBeInTheDocument();
  expect(screen.getByText('Name: Ada')).toBeInTheDocument();
  expect(screen.getByText('Surname: Lovelace')).toBeInTheDocument();
  expect(screen.getByText('Email: ada@example.org')).toBeInTheDocument();
});

test('shows a fallback for profile values that are missing', () => {
  renderUserInfo({});

  expect(screen.getAllByText(/: Unknown$/)).toHaveLength(4);
});
