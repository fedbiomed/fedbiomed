// This file is originally part of Fed-BioMed
// SPDX-License-Identifier: Apache-2.0

import axios from 'axios';
import { EP_NODE_CONFIG } from '../../constants';
import {
  NODE_CONFIG_ERROR,
  NODE_CONFIG_LOADING,
  NODE_CONFIG_SUCCESS,
  NODE_CONFIG_WRITE_CONFLICT,
  NODE_CONFIG_WRITE_ERROR,
  NODE_CONFIG_WRITE_LOADING,
  NODE_CONFIG_WRITE_SUCCESS,
} from './actions';
import { fetchNodeConfig, writeNodeConfig } from './nodeConfigActions';

jest.mock('axios', () => ({
  __esModule: true,
  default: {
    get: jest.fn(),
    patch: jest.fn(),
  },
}));

beforeEach(() => {
  jest.clearAllMocks();
});

test('writes the config and dispatches the mapped success result', async () => {
  const sections = {
    security: {
      values: { minimum_samples: 8 },
      base_values: { minimum_samples: 2 },
    },
  };
  const result = {
    sections: { security: { minimum_samples: 8 } },
    node_state: 'running',
    requires_restart: true,
    config_modified_after_startup: true,
    config_startup_check_message: 'Restart required',
  };
  const dispatch = jest.fn();

  axios.patch.mockResolvedValue({
    data: { result, message: 'Configuration saved' },
  });

  await expect(
    writeNodeConfig(sections, { force: true })(dispatch)
  ).resolves.toBe(result);

  expect(axios.patch).toHaveBeenCalledWith(EP_NODE_CONFIG, {
    sections,
    force: true,
  });
  expect(dispatch).toHaveBeenNthCalledWith(1, {
    type: NODE_CONFIG_WRITE_LOADING,
    payload: true,
  });
  expect(dispatch).toHaveBeenNthCalledWith(2, {
    type: NODE_CONFIG_WRITE_SUCCESS,
    payload: {
      sections: result.sections,
      nodeState: 'running',
      requiresRestart: true,
      configModifiedAfterStartup: true,
      configStartupCheckMessage: 'Restart required',
      message: 'Configuration saved',
    },
  });
  expect(dispatch).toHaveBeenNthCalledWith(3, {
    type: NODE_CONFIG_WRITE_LOADING,
    payload: false,
  });
});

test('dispatches a conflict and returns its result when the config changed', async () => {
  const conflictResult = {
    sections: { security: { minimum_samples: 5 } },
  };
  const dispatch = jest.fn();

  axios.patch.mockRejectedValue({
    response: {
      status: 409,
      data: {
        message: 'Configuration file has changed',
        result: conflictResult,
      },
    },
  });

  await expect(writeNodeConfig({})(dispatch)).resolves.toEqual({
    conflict: true,
    result: conflictResult,
  });

  expect(dispatch).toHaveBeenNthCalledWith(2, {
    type: NODE_CONFIG_WRITE_CONFLICT,
    payload: {
      message: 'Configuration file has changed',
      result: conflictResult,
    },
  });
  expect(dispatch).toHaveBeenNthCalledWith(3, {
    type: NODE_CONFIG_WRITE_LOADING,
    payload: false,
  });
});

test('dispatches the server error message and returns null', async () => {
  const dispatch = jest.fn();

  axios.patch.mockRejectedValue({
    response: {
      status: 500,
      data: { message: 'Configuration could not be saved' },
    },
  });

  await expect(writeNodeConfig({})(dispatch)).resolves.toBeNull();

  expect(axios.patch).toHaveBeenCalledWith(EP_NODE_CONFIG, {
    sections: {},
    force: false,
  });
  expect(dispatch).toHaveBeenNthCalledWith(2, {
    type: NODE_CONFIG_WRITE_ERROR,
    payload: 'Configuration could not be saved',
  });
  expect(dispatch).toHaveBeenNthCalledWith(3, {
    type: NODE_CONFIG_WRITE_LOADING,
    payload: false,
  });
});

test('uses the fallback error message when the request has no response', async () => {
  const dispatch = jest.fn();

  axios.patch.mockRejectedValue(new Error('Network unavailable'));

  await expect(writeNodeConfig({})(dispatch)).resolves.toBeNull();

  expect(dispatch).toHaveBeenNthCalledWith(2, {
    type: NODE_CONFIG_WRITE_ERROR,
    payload: 'Could not update node configuration',
  });
  expect(dispatch).toHaveBeenNthCalledWith(3, {
    type: NODE_CONFIG_WRITE_LOADING,
    payload: false,
  });
});

test('fetches the config and dispatches the returned result', async () => {
  const result = {
    sections: { security: { minimum_samples: 8 } },
    node_state: 'running',
  };
  const dispatch = jest.fn();

  axios.get.mockResolvedValue({ data: { result } });

  await fetchNodeConfig()(dispatch);

  expect(axios.get).toHaveBeenCalledWith(EP_NODE_CONFIG);
  expect(dispatch).toHaveBeenNthCalledWith(1, {
    type: NODE_CONFIG_LOADING,
    payload: true,
  });
  expect(dispatch).toHaveBeenNthCalledWith(2, {
    type: NODE_CONFIG_SUCCESS,
    payload: result,
  });
  expect(dispatch).toHaveBeenNthCalledWith(3, {
    type: NODE_CONFIG_LOADING,
    payload: false,
  });
});

test('uses an empty result when the response has no config result', async () => {
  const dispatch = jest.fn();

  axios.get.mockResolvedValue({ data: { result: null } });

  await fetchNodeConfig()(dispatch);

  expect(dispatch).toHaveBeenNthCalledWith(2, {
    type: NODE_CONFIG_SUCCESS,
    payload: {},
  });
});

test('dispatches the server error when fetching the config fails', async () => {
  const dispatch = jest.fn();

  axios.get.mockRejectedValue({
    response: { data: { message: 'Configuration is unavailable' } },
  });

  await fetchNodeConfig()(dispatch);

  expect(dispatch).toHaveBeenNthCalledWith(2, {
    type: NODE_CONFIG_ERROR,
    payload: 'Configuration is unavailable',
  });
  expect(dispatch).toHaveBeenNthCalledWith(3, {
    type: NODE_CONFIG_LOADING,
    payload: false,
  });
});

test('uses a fallback error when the fetch request has no response', async () => {
  const dispatch = jest.fn();

  axios.get.mockRejectedValue(new Error('Network unavailable'));

  await fetchNodeConfig()(dispatch);

  expect(dispatch).toHaveBeenNthCalledWith(2, {
    type: NODE_CONFIG_ERROR,
    payload: 'Could not get node configuration',
  });
  expect(dispatch).toHaveBeenNthCalledWith(3, {
    type: NODE_CONFIG_LOADING,
    payload: false,
  });
});
