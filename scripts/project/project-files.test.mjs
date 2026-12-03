import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, mkdir, readFile, readdir, rm, symlink, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {Readable} from 'node:stream';
import {atomicWrite, fingerprint, projectName, receiveFile, safeAssetPath} from './project-files.mjs';

async function temporary(t) {
  const directory = await mkdtemp(join(tmpdir(), 'fractalsync-storage-'));
  t.after(() => rm(directory, {recursive:true, force:true}));
  return directory;
}

test('filenames cannot escape the project directory or use Windows device names', () => {
  assert.equal(projectName(' My composition '), 'My composition.fractalsync');
  assert.equal(projectName('Ænemus.fractalsync'), 'Ænemus.fractalsync');
  for (const name of ['', '../elsewhere', 'folder/file', 'folder\\file', '.recovery', 'CON', 'lpt1', 'a:b', 'a\0b']) {
    assert.throws(() => projectName(name), undefined, name);
  }
});

test('atomic saves preserve a changed destination and remove incomplete siblings', async t => {
  const directory = await temporary(t);
  const path = join(directory, 'song.fractalsync');
  const first = await atomicWrite(path, 'first', {expectedHash:null});
  assert.equal(await fingerprint(path), first);
  const second = await atomicWrite(path, 'second', {expectedHash:first});
  assert.notEqual(first, second);
  await writeFile(path, 'external edit');
  await assert.rejects(atomicWrite(path, 'would overwrite', {expectedHash:second}), /changed on disk/);
  assert.equal(await readFile(path, 'utf8'), 'external edit');
  assert.deepEqual(await readdir(directory), ['song.fractalsync']);

  const occupied = join(directory, 'occupied.fractalsync');
  await mkdir(occupied);
  await writeFile(join(occupied, 'keep.txt'), 'keep');
  await assert.rejects(atomicWrite(occupied, 'cannot replace a directory'));
  assert.equal(await readFile(join(occupied, 'keep.txt'), 'utf8'), 'keep');
  assert(!(await readdir(directory)).some(name => name.endsWith('.tmp')));
});

test('failed bounded uploads leave no partial file', async t => {
  const directory = await temporary(t);
  await assert.rejects(receiveFile(Readable.from([Buffer.alloc(5), Buffer.alloc(6)]), directory, 10), /size limit/);
  assert.deepEqual(await readdir(directory), []);
  const upload = await receiveFile(Readable.from([Buffer.from('asset')]), directory, 10);
  assert.equal(upload.byte_length, 5);
  assert.equal(upload.sha256, await fingerprint(upload.path));
});

test('asset resolution checks exact bytes and rejects a symlink outside the project', async t => {
  const directory = await temporary(t);
  await mkdir(join(directory, 'project', 'media'), {recursive:true});
  const root = join(directory, 'project');
  const path = join(root, 'media', 'audio');
  await writeFile(path, 'original');
  const asset = {name:'audio.wav',location:'media/audio',byte_length:8,sha256:await fingerprint(path)};
  assert.equal(await safeAssetPath(root, asset), path);
  await writeFile(path, 'modified');
  await assert.rejects(safeAssetPath(root, asset), /content mismatch/);
  await writeFile(join(directory, 'outside'), 'original');
  await symlink(join(directory, 'outside'), join(root, 'media', 'outside'));
  await assert.rejects(safeAssetPath(root, {...asset,location:'media/outside'}, {verify:false}), /outside the project/);
});
