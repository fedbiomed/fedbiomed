// This file is originally part of Fed-BioMed
// SPDX-License-Identifier: Apache-2.0

import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import Configuration from './Configuration';

jest.mock('react-redux', () => ({
  connect: () => (Component) => Component,
}));

jest.mock('@elastic/eui', () => {
  const React = jest.requireActual('react');
  const Button = ({
    children,
    isDisabled,
    isLoading,
    iconType,
    fill,
    color,
    size,
    ...props
  }) => (
    <button disabled={isDisabled} {...props}>
      {children}
    </button>
  );
  const Modal = ({ children }) => <div role="dialog">{children}</div>;

  return {
    EuiButton: Button,
    EuiButtonEmpty: Button,
    EuiButtonIcon: ({ 'aria-label': label, onClick }) => (
      <button aria-label={label} onClick={onClick} />
    ),
    EuiCallOut: ({ children, title }) => (
      <div>
        <h2>{title}</h2>
        {children}
      </div>
    ),
    EuiFieldNumber: ({ disabled, onChange, value, ...props }) => (
      <input
        type="number"
        disabled={disabled}
        onChange={onChange}
        value={value}
        {...props}
      />
    ),
    EuiFieldText: ({ disabled, onChange, value, ...props }) => (
      <input
        type="text"
        disabled={disabled}
        onChange={onChange}
        value={value}
        {...props}
      />
    ),
    EuiIcon: () => <span aria-hidden="true" />,
    EuiModal: Modal,
    EuiModalBody: ({ children }) => <div>{children}</div>,
    EuiModalFooter: ({ children }) => <div>{children}</div>,
    EuiModalHeader: ({ children }) => <div>{children}</div>,
    EuiModalHeaderTitle: ({ children }) => <h2>{children}</h2>,
    EuiNotificationBadge: ({ children }) => <span>{children}</span>,
    EuiSelect: ({ disabled, onChange, options, value, ...props }) => (
      <select
        disabled={disabled}
        onChange={onChange}
        value={value}
        {...props}
      >
        {options.map(({ value: optionValue, text }) => (
          <option key={optionValue} value={optionValue}>
            {text}
          </option>
        ))}
      </select>
    ),
    EuiSpacer: () => null,
    EuiTab: ({ children, onClick, isSelected }) => (
      <button aria-selected={isSelected} onClick={onClick}>
        {children}
      </button>
    ),
    EuiTabs: ({ children }) => <div>{children}</div>,
    EuiText: ({ children }) => <div>{children}</div>,
  };
});

jest.mock('./Certificates', () => ({
  OwnCertificateModal: () => null,
  ResearcherCertificateModal: () => null,
}));

jest.mock('../../store/actions/certificatesActions', () => ({
  downloadOwnCertificate: jest.fn(),
}));

jest.mock('../../store/actions/nodeConfigActions', () => ({
  fetchNodeConfig: jest.fn(),
  resetNodeConfigMessages: jest.fn(),
  writeNodeConfig: jest.fn(),
}));

jest.mock('../../store/actions/nodeManagementActions', () => ({
  executeNodeAction: jest.fn(),
  fetchNodeProcessState: jest.fn(),
}));

const sections = {
  security: {
    label: 'Security',
    fields: {
      training_plan_approval: {
        label: 'Training plan approval',
        type: 'boolean',
        editable: true,
        value: false,
      },
    },
  },
};

const integerSections = {
  security: {
    label: 'Security',
    fields: {
      minimum_samples: {
        label: 'Minimum samples',
        type: 'integer',
        editable: true,
        min: 1,
        value: 2,
      },
    },
  },
};

const makeProps = (overrides = {}) => ({
  sections,
  nodeState: 'stopped',
  requiresRestart: false,
  loading: false,
  writing: false,
  error: null,
  writeError: null,
  writeConflict: null,
  successMessage: null,
  configModifiedAfterStartup: false,
  configStartupCheckMessage: null,
  processState: { state: 'stopped', node_args: {} },
  fetchNodeConfig: jest.fn(),
  writeNodeConfig: jest.fn().mockResolvedValue({}),
  resetNodeConfigMessages: jest.fn(),
  executeNodeAction: jest.fn(),
  fetchNodeProcessState: jest.fn(),
  downloadOwnCertificate: jest.fn(),
  fetchProcessStateOnMount: false,
  ...overrides,
});

test('reviews and saves an edited config value with its loaded baseline', async () => {
  const user = userEvent.setup();
  const props = makeProps();
  render(<Configuration {...props} />);

  expect(props.fetchNodeConfig).toHaveBeenCalledTimes(1);
  expect(screen.getByText('No unsaved changes')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Review' })).toBeDisabled();

  await user.click(screen.getByRole('button', { name: 'True' }));

  expect(screen.getByText('1 unsaved change')).toBeInTheDocument();
  expect(screen.getByText('was False')).toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: 'Review' }));

  const dialog = screen.getByRole('dialog');
  expect(within(dialog).getByText('Review changes (1)')).toBeInTheDocument();
  const headers = within(dialog).getAllByRole('columnheader');
  expect(headers.map((header) => header.textContent)).toEqual([
    'Field',
    'Current',
    'New',
  ]);
  const row = within(dialog).getByRole('row', { name: /Training plan approval/ });
  const [, currentValue, newValue] = within(row).getAllByRole('cell');
  expect(currentValue).toHaveTextContent(/^False$/);
  expect(newValue).toHaveTextContent(/^True$/);
  expect(props.writeNodeConfig).not.toHaveBeenCalled();

  await user.click(within(dialog).getByRole('button', { name: 'Save' }));

  expect(props.writeNodeConfig).toHaveBeenCalledTimes(1);
  expect(props.writeNodeConfig).toHaveBeenCalledWith(
    {
      security: {
        values: { training_plan_approval: true },
        base_values: { training_plan_approval: false },
      },
    },
    { force: false }
  );
  await waitFor(() => {
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });
});

test('resets an edited value to the loaded config', async () => {
  const user = userEvent.setup();
  const props = makeProps();
  render(<Configuration {...props} />);

  await user.click(screen.getByRole('button', { name: 'True' }));
  expect(screen.getByText('1 unsaved change')).toBeInTheDocument();

  props.resetNodeConfigMessages.mockClear();
  await user.click(screen.getByRole('button', { name: 'Reset' }));

  expect(screen.getByText('No unsaved changes')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'False' })).toHaveAttribute(
    'aria-pressed',
    'true'
  );
  expect(props.resetNodeConfigMessages).toHaveBeenCalledTimes(1);
  expect(props.writeNodeConfig).not.toHaveBeenCalled();
});

test('saves changes and refreshes the node after restarting', async () => {
  const user = userEvent.setup();
  let resolveRestart;
  const executeNodeAction = jest.fn(() => new Promise((resolve) => {
    resolveRestart = resolve;
  }));
  const props = makeProps({
    nodeState: 'running',
    processState: { state: 'running', node_args: {} },
    executeNodeAction,
  });
  render(<Configuration {...props} />);

  await user.click(screen.getByRole('button', { name: 'True' }));
  await user.click(screen.getByRole('button', { name: 'Review' }));
  expect(
    screen.getByText(/The node is running\. Changes apply after the node restarts\./)
  ).toBeInTheDocument();

  await user.click(
    within(screen.getByRole('dialog')).getByRole('button', {
      name: 'Save & Restart',
    })
  );

  expect(props.writeNodeConfig).toHaveBeenCalledWith(
    {
      security: {
        values: { training_plan_approval: true },
        base_values: { training_plan_approval: false },
      },
    },
    { force: false }
  );
  expect(props.executeNodeAction).toHaveBeenCalledWith('restart', {});
  expect(props.fetchNodeProcessState).not.toHaveBeenCalled();
  expect(props.fetchNodeConfig).toHaveBeenCalledTimes(1);

  await act(async () => {
    resolveRestart();
  });

  expect(props.fetchNodeProcessState).toHaveBeenCalledWith({
    markRefresh: true,
  });
  expect(props.fetchNodeConfig).toHaveBeenCalledTimes(2);
});

test('normalizes an integer below its minimum in the review and save request', async () => {
  const user = userEvent.setup();
  const props = makeProps({ sections: integerSections });
  render(<Configuration {...props} />);

  fireEvent.change(screen.getByRole('spinbutton'), {
    target: { value: '0' },
  });

  expect(screen.getByText('was 2')).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Review' }));

  const dialog = screen.getByRole('dialog');
  const row = within(dialog).getByRole('row', { name: /Minimum samples/ });
  const [, currentValue, newValue] = within(row).getAllByRole('cell');
  expect(currentValue).toHaveTextContent(/^2$/);
  expect(newValue).toHaveTextContent(/^1$/);
  await user.click(within(dialog).getByRole('button', { name: 'Save' }));

  expect(props.writeNodeConfig).toHaveBeenCalledWith(
    {
      security: {
        values: { minimum_samples: 1 },
        base_values: { minimum_samples: 2 },
      },
    },
    { force: false }
  );
});

test.each([
  ['Save', 'Overwrite', 'stopped', []],
  ['Save & Restart', 'Overwrite & Restart', 'running', [['restart', { gpu_num: 1 }]]],
])('%s waits for a successful overwrite after a config conflict', async (
  saveLabel, overwriteLabel, state, expectedRestartCalls
) => {
  const user = userEvent.setup();
  const conflict = {
    sections: {
      security: {
        conflicts: {
          training_plan_approval: {
            base: false,
            current: true,
            requested: true,
          },
        },
      },
    },
  };
  const updates = {
    security: {
      values: { training_plan_approval: true },
      base_values: { training_plan_approval: false },
    },
  };
  let resolveOverwrite;
  const writeNodeConfig = jest.fn()
    .mockResolvedValueOnce({ conflict: true, result: conflict })
    .mockImplementationOnce(() => new Promise((resolve) => {
      resolveOverwrite = resolve;
    }));
  const props = makeProps({
    nodeState: state,
    processState: { state, node_args: { gpu_num: 1 } },
    writeNodeConfig,
  });
  const { rerender } = render(<Configuration {...props} />);

  await user.click(screen.getByRole('button', { name: 'True' }));
  await user.click(screen.getByRole('button', { name: 'Review' }));
  await user.click(
    within(screen.getByRole('dialog')).getByRole('button', { name: saveLabel })
  );

  await waitFor(() => {
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });
  expect(writeNodeConfig).toHaveBeenCalledTimes(1);
  expect(writeNodeConfig).toHaveBeenNthCalledWith(1, updates, { force: false });
  expect(props.executeNodeAction).not.toHaveBeenCalled();
  rerender(<Configuration {...props} writeConflict={conflict} />);

  const conflictDialog = screen.getByRole('dialog');
  expect(
    within(conflictDialog).getByText(/shown value "False".*requested value "True"/)
  ).toBeInTheDocument();
  await user.click(
    within(conflictDialog).getByRole('button', { name: overwriteLabel })
  );

  expect(writeNodeConfig).toHaveBeenCalledTimes(2);
  expect(writeNodeConfig).toHaveBeenNthCalledWith(2, updates, { force: true });
  expect(props.executeNodeAction).not.toHaveBeenCalled();

  await act(async () => {
    resolveOverwrite({ sections: { security: updates.security.values } });
  });
  expect(props.executeNodeAction.mock.calls).toEqual(expectedRestartCalls);

  rerender(
    <Configuration
      {...props}
      writeConflict={null}
      successMessage="Configuration saved"
    />
  );
  expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  expect(screen.getByText('Configuration saved')).toBeInTheDocument();
});
