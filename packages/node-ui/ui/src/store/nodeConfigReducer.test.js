// This file is originally part of Fed-BioMed
// SPDX-License-Identifier: Apache-2.0

import { nodeConfigReducer } from './nodeConfigReducer';
import {
  NODE_CONFIG_ERROR,
  NODE_CONFIG_LOADING,
  NODE_CONFIG_RESET_MESSAGES,
  NODE_CONFIG_SUCCESS,
  NODE_CONFIG_WRITE_CONFLICT,
  NODE_CONFIG_WRITE_ERROR,
  NODE_CONFIG_WRITE_LOADING,
  NODE_CONFIG_WRITE_SUCCESS,
} from './actions/actions';

const stateWithConfig = {
  sections: {
    security: {
      label: 'Security',
      fields: {
        minimum_samples: {
          label: 'Minimum samples',
          type: 'integer',
          value: 2,
        },
        training_plan_approval: {
          label: 'Training plan approval',
          type: 'boolean',
          value: true,
        },
      },
    },
  },
  loading: false,
  writing: true,
  error: null,
  writeError: 'Previous error',
  writeConflict: { previous: true },
  successMessage: null,
  nodeState: 'stopped',
  requiresRestart: false,
  configModifiedAfterStartup: false,
  configStartupCheckMessage: null,
};

test('applies saved values without mutating field metadata or prior state', () => {
  const next = nodeConfigReducer(stateWithConfig, {
    type: NODE_CONFIG_WRITE_SUCCESS,
    payload: {
      sections: { security: { minimum_samples: 8 } },
      nodeState: 'running',
      requiresRestart: true,
      configModifiedAfterStartup: true,
      configStartupCheckMessage: 'Restart required',
      message: 'Configuration saved',
    },
  });

  expect(next.sections.security.fields.minimum_samples).toEqual({
    label: 'Minimum samples',
    type: 'integer',
    value: 8,
  });
  expect(next.sections.security.fields.training_plan_approval).toBe(
    stateWithConfig.sections.security.fields.training_plan_approval
  );
  expect(next.sections).not.toBe(stateWithConfig.sections);
  expect(stateWithConfig.sections.security.fields.minimum_samples.value).toBe(2);
  expect(next).toMatchObject({
    nodeState: 'running',
    requiresRestart: true,
    configModifiedAfterStartup: true,
    configStartupCheckMessage: 'Restart required',
    writeError: null,
    writeConflict: null,
    successMessage: 'Configuration saved',
  });
});

test('records a write conflict without changing the saved sections', () => {
  const state = {
    ...stateWithConfig,
    successMessage: 'Previous success',
  };
  const conflict = { sections: { security: { minimum_samples: 7 } } };

  const next = nodeConfigReducer(state, {
    type: NODE_CONFIG_WRITE_CONFLICT,
    payload: {
      message: 'Configuration file has changed',
      result: conflict,
    },
  });

  expect(next.sections).toBe(state.sections);
  expect(next.writeError).toBe('Configuration file has changed');
  expect(next.writeConflict).toBe(conflict);
  expect(next.successMessage).toBeNull();
});

test('sets config loading and clears errors only when loading starts', () => {
  const state = {
    ...stateWithConfig,
    error: 'Previous error',
  };

  const loading = nodeConfigReducer(state, {
    type: NODE_CONFIG_LOADING,
    payload: true,
  });
  const loaded = nodeConfigReducer(state, {
    type: NODE_CONFIG_LOADING,
    payload: false,
  });

  expect(loading).toMatchObject({ loading: true, error: null });
  expect(loaded).toMatchObject({ loading: false, error: 'Previous error' });
});

test('stores the loaded config and clears stale errors and conflicts', () => {
  const conflict = { sections: {} };

  const next = nodeConfigReducer(
    {
      ...stateWithConfig,
      error: 'Previous error',
      writeConflict: conflict,
      requiresRestart: true,
    },
    {
      type: NODE_CONFIG_SUCCESS,
      payload: {
        sections: { security: { fields: {} } },
        node_state: 'running',
        config_modified_after_startup: true,
        config_startup_check_message: 'Configuration changed after startup',
      },
    }
  );

  expect(next).toMatchObject({
    sections: { security: { fields: {} } },
    nodeState: 'running',
    configModifiedAfterStartup: true,
    configStartupCheckMessage: 'Configuration changed after startup',
    requiresRestart: false,
    error: null,
    writeConflict: null,
  });
});

test('records a config loading error', () => {
  const next = nodeConfigReducer(stateWithConfig, {
    type: NODE_CONFIG_ERROR,
    payload: 'Could not get node configuration',
  });

  expect(next.error).toBe('Could not get node configuration');
});

test('sets writing state and clears a previous write error only when writing starts', () => {
  const state = {
    ...stateWithConfig,
    writeError: 'Previous error',
  };

  const writing = nodeConfigReducer(state, {
    type: NODE_CONFIG_WRITE_LOADING,
    payload: true,
  });
  const written = nodeConfigReducer(state, {
    type: NODE_CONFIG_WRITE_LOADING,
    payload: false,
  });

  expect(writing).toMatchObject({ writing: true, writeError: null });
  expect(written).toMatchObject({
    writing: false,
    writeError: 'Previous error',
  });
});

test('records a write error and clears stale conflict and success messages', () => {
  const next = nodeConfigReducer(
    {
      ...stateWithConfig,
      writeConflict: { previous: true },
      successMessage: 'Previous success',
    },
    {
      type: NODE_CONFIG_WRITE_ERROR,
      payload: 'Could not update node configuration',
    }
  );

  expect(next).toMatchObject({
    writeError: 'Could not update node configuration',
    writeConflict: null,
    successMessage: null,
  });
});

test('resets messages without changing config or loading state', () => {
  const state = {
    ...stateWithConfig,
    loading: true,
    error: 'Read error',
    writeError: 'Write error',
    writeConflict: { previous: true },
    successMessage: 'Saved',
  };

  const next = nodeConfigReducer(state, {
    type: NODE_CONFIG_RESET_MESSAGES,
  });

  expect(next).toMatchObject({
    sections: state.sections,
    loading: true,
    error: null,
    writeError: null,
    writeConflict: null,
    successMessage: null,
  });
});

test('returns the initial state for an unknown action when no state exists', () => {
  expect(nodeConfigReducer(undefined, { type: 'UNKNOWN_ACTION' })).toMatchObject({
    sections: {},
    loading: false,
    writing: false,
    error: null,
    writeError: null,
    writeConflict: null,
    successMessage: null,
  });
});

test('returns the same state for an unknown action', () => {
  expect(
    nodeConfigReducer(stateWithConfig, { type: 'UNKNOWN_ACTION' })
  ).toBe(stateWithConfig);
});
