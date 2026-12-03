import { useEffect, useRef } from 'react';
import { useDispatch, useSelector } from 'react-redux';

import { usePageVisible } from '../backgroundJobs/usePageVisible';
import { selectToken } from '../preferences/preferenceSlice';
import { useConnectionFallback } from '../runLive/useRunLive';
import type { AppDispatch } from '../store';
import type { WorkspaceState } from '../workspace/workspaceSlice';
import { loadActivityNow, resetActivity } from './activitySlice';

/**
 * Keeps the Activity snapshot loaded for the whole app: the sidebar's marks
 * and count read it. Loads once per token and workspace, and when the tab
 * comes back into view.
 *
 * Freshness is event-driven now: the global SSE stream feeds the ordered
 * ``runLive`` kernel and the Activity pages overlay its updates directly.
 * There is no slower timer whole-refetch. If the stream is down,
 * {@link useConnectionFallback} short-polls the snapshot; when the stream
 * recovers it stops the loop and runs one gap-fill read.
 *
 * A new token clears what the last one loaded first, so its runs and marks
 * don't show until the new snapshot lands. A switch of workspace clears it
 * too (in the slice) and loads the new workspace's at once.
 */
export default function useActivityLoader(): void {
  const dispatch = useDispatch<AppDispatch>();
  const token = useSelector(selectToken);
  const workspaceId = useSelector(
    (state: { workspace?: WorkspaceState }) => state.workspace?.current,
  );
  const visible = usePageVisible();
  const loadedFor = useRef(token);

  useEffect(() => {
    if (loadedFor.current === token) return;
    loadedFor.current = token;
    dispatch(resetActivity());
  }, [dispatch, token]);

  // Snapshot-first load whenever the visible tab, token or workspace changes.
  useEffect(() => {
    if (!visible) return;
    void dispatch(loadActivityNow('poll'));
  }, [dispatch, token, visible, workspaceId]);

  // Outage-only short polling + reconnect gap-fill. While healthy the stream
  // events update the views incrementally and this starts no timer.
  useConnectionFallback(() => void dispatch(loadActivityNow('poll')));
}
