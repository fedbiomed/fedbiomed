// This file is originally part of Fed-BioMed
// SPDX-License-Identifier: Apache-2.0

import { useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { CheckBox, Label, Select, Tag, Text, TextArea } from './Inputs';

test('checkbox toggles its checked state and reports changes', async () => {
  const user = userEvent.setup();
  const onChange = jest.fn();

  render(
    <CheckBox
      name="ignore_reference_csv"
      checked={false}
      onChange={onChange}
    >
      Use only test data
    </CheckBox>
  );

  const checkbox = screen.getByRole('checkbox', { name: 'Use only test data' });
  expect(checkbox).not.toBeChecked();

  await user.click(checkbox);
  expect(checkbox).toBeChecked();
  expect(onChange).toHaveBeenLastCalledWith(true);

  await user.click(checkbox);
  expect(checkbox).not.toBeChecked();
  expect(onChange).toHaveBeenLastCalledWith(false);
});

test('associates a label with the text input and reports edits', async () => {
  const user = userEvent.setup();
  const onChange = jest.fn();

  const ControlledText = () => {
    const [value, setValue] = useState('');
    const handleChange = (event) => {
      onChange(event.target.value);
      setValue(event.target.value);
    };

    return (
      <>
        <Label for="node-name">Node name</Label>
        <Text
          id="node-name"
          type="text"
          value={value}
          onChange={handleChange}
        />
      </>
    );
  };
  render(<ControlledText />);

  const input = screen.getByRole('textbox', { name: 'Node name' });
  await user.type(input, 'A');

  expect(onChange).toHaveBeenLastCalledWith('A');
});

test('reports text area edits to its parent', async () => {
  const user = userEvent.setup();
  const onChange = jest.fn();

  const ControlledTextArea = () => {
    const [value, setValue] = useState('');
    const handleChange = (event) => {
      onChange(event.target.value);
      setValue(event.target.value);
    };

    return (
      <TextArea
        id="description"
        value={value}
        onChange={handleChange}
        placeholder="Describe the dataset"
      />
    );
  };
  render(<ControlledTextArea />);

  const textArea = screen.getByPlaceholderText('Describe the dataset');
  await user.type(textArea, 'A');

  expect(onChange).toHaveBeenLastCalledWith('A');
});

test('reports the selected option', async () => {
  const user = userEvent.setup();
  const onChange = jest.fn();

  render(
    <Select
      name="dataset-type"
      options={[
        { name: 'CSV', value: 'csv' },
        { name: 'Medical folder', value: 'medical-folder' },
      ]}
      onChange={onChange}
    />
  );

  await user.selectOptions(screen.getByRole('combobox'), 'medical-folder');

  expect(onChange.mock.calls[0][0].target.value).toBe('medical-folder');
});

test('adds and removes tags while reporting each updated list', async () => {
  const user = userEvent.setup();
  const onChange = jest.fn();
  const onTagsChange = jest.fn();

  render(
    <Tag
      name="tags"
      tags={[]}
      onChange={onChange}
      onTagsChange={onTagsChange}
      placeholder="Add a tag"
    />
  );

  const input = screen.getByPlaceholderText('Add a tag');
  await user.type(input, 'cardiology');
  fireEvent.keyDown(input, { key: 'Enter', keyCode: 13, which: 13 });

  expect(screen.getByText('cardiology')).toBeInTheDocument();
  expect(onTagsChange).toHaveBeenLastCalledWith('tags', ['cardiology']);
  expect(onChange.mock.calls[0][0].target).toEqual({
    name: 'tags',
    value: ['cardiology'],
  });

  await user.click(screen.getByRole('button', { name: 'X' }));

  expect(screen.queryByText('cardiology')).not.toBeInTheDocument();
  expect(onTagsChange).toHaveBeenLastCalledWith('tags', []);
  expect(onChange.mock.calls[1][0].target).toEqual({
    name: 'tags',
    value: [],
  });
});
