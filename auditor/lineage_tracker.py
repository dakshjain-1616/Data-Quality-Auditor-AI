"""
NEO Data Quality Auditor - Data Lineage Tracker

Event-sourced tracker that logs each transformation step with:
- Timestamp
- Description
- Affected columns
- Row counts before/after
- Export as JSON audit trail
"""

import json
import time
from datetime import datetime
from typing import Dict, List, Any, Optional


class LineageTracker:
    """Tracks data lineage through transformation steps."""

    def __init__(self, source_name: str = "unknown"):
        self.source_name = source_name
        self.original_shape: Optional[tuple] = None
        self.current_shape: Optional[tuple] = None
        self.events: List[Dict[str, Any]] = []
        self.column_history: Dict[str, List[str]] = {}
        self._record_event(
            event_type="init",
            description=f"Lineage tracking initialized for source: {source_name}",
            affected_columns=[],
            details={"source_name": source_name},
        )

    def _record_event(
        self,
        event_type: str,
        description: str,
        affected_columns: List[str],
        details: Optional[Dict[str, Any]] = None,
        rows_before: Optional[int] = None,
        rows_after: Optional[int] = None,
    ) -> None:
        """Internal method to record a lineage event."""
        event = {
            "event_id": len(self.events),
            "event_type": event_type,
            "timestamp": datetime.now().isoformat(),
            "unix_timestamp": time.time(),
            "description": description,
            "affected_columns": affected_columns,
            "rows_before": rows_before,
            "rows_after": rows_after,
            "details": details or {},
        }
        self.events.append(event)

    def log_load(
        self,
        df_shape: tuple,
        source: Optional[str] = None,
        columns: Optional[List[str]] = None,
    ) -> None:
        """Log initial data load event."""
        self.original_shape = df_shape
        self.current_shape = df_shape
        self._record_event(
            event_type="load",
            description=f"Loaded data: {df_shape[0]} rows, {df_shape[1]} columns",
            affected_columns=columns or [],
            details={
                "source": source or self.source_name,
                "shape": list(df_shape),
            },
            rows_before=0,
            rows_after=df_shape[0],
        )

    def log_transform(
        self,
        description: str,
        affected_columns: List[str],
        shape_before: tuple,
        shape_after: tuple,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log a transformation event."""
        self.current_shape = shape_after
        self._record_event(
            event_type="transform",
            description=description,
            affected_columns=affected_columns,
            details=details or {},
            rows_before=shape_before[0],
            rows_after=shape_after[0],
        )

    def log_drop_columns(
        self,
        dropped_columns: List[str],
        shape_before: tuple,
        shape_after: tuple,
    ) -> None:
        """Log column removal."""
        self._record_event(
            event_type="drop_columns",
            description=f"Dropped {len(dropped_columns)} columns: {', '.join(dropped_columns)}",
            affected_columns=dropped_columns,
            details={"dropped_columns": dropped_columns},
            rows_before=shape_before[0],
            rows_after=shape_after[0],
        )

    def log_drop_rows(
        self,
        reason: str,
        count: int,
        affected_columns: List[str],
        shape_before: tuple,
        shape_after: tuple,
    ) -> None:
        """Log row removal."""
        self._record_event(
            event_type="drop_rows",
            description=f"Dropped {count} rows: {reason}",
            affected_columns=affected_columns,
            details={
                "reason": reason,
                "rows_dropped": count,
            },
            rows_before=shape_before[0],
            rows_after=shape_after[0],
        )

    def log_quality_check(self, check_name: str, details: Dict[str, Any]) -> None:
        """Log a quality check as a lineage event."""
        self._record_event(
            event_type="quality_check",
            description=f"Quality check: {check_name}",
            affected_columns=details.get("affected_columns", []),
            details={
                "check_name": check_name,
                "status": details.get("status"),
                "severity": details.get("severity"),
                "metrics": details.get("metrics", {}),
            },
            rows_before=self.current_shape[0] if self.current_shape else None,
            rows_after=self.current_shape[0] if self.current_shape else None,
        )

    def log_bias_check(self, sensitive_col: str, details: Dict[str, Any]) -> None:
        """Log a bias check as a lineage event."""
        self._record_event(
            event_type="bias_check",
            description=f"Bias check on '{sensitive_col}'",
            affected_columns=[sensitive_col],
            details={
                "metric": details.get("metric"),
                "status": details.get("status"),
                "severity": details.get("severity"),
                "metrics": details.get("metrics", {}),
            },
        )

    def log_custom(
        self,
        event_type: str,
        description: str,
        affected_columns: Optional[List[str]] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log a custom lineage event."""
        self._record_event(
            event_type=event_type,
            description=description,
            affected_columns=affected_columns or [],
            details=details or {},
            rows_before=self.current_shape[0] if self.current_shape else None,
            rows_after=self.current_shape[0] if self.current_shape else None,
        )

    def export_json(self, filepath: Optional[str] = None) -> str:
        """Export the full lineage trail as JSON.

        Args:
            filepath: If provided, save to file.

        Returns:
            JSON string of the lineage trail.
        """
        output = {
            "source_name": self.source_name,
            "original_shape": list(self.original_shape) if self.original_shape else None,
            "current_shape": list(self.current_shape) if self.current_shape else None,
            "total_events": len(self.events),
            "events": self.events,
        }
        json_str = json.dumps(output, indent=2, default=str)

        if filepath:
            with open(filepath, "w") as f:
                f.write(json_str)

        return json_str

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the lineage trail."""
        event_types = {}
        for event in self.events:
            et = event["event_type"]
            event_types[et] = event_types.get(et, 0) + 1

        return {
            "source_name": self.source_name,
            "original_shape": self.original_shape,
            "current_shape": self.current_shape,
            "total_events": len(self.events),
            "event_type_counts": event_types,
            "first_event": self.events[0]["timestamp"] if self.events else None,
            "last_event": self.events[-1]["timestamp"] if self.events else None,
        }

    def reset(self, source_name: Optional[str] = None) -> None:
        """Reset the lineage tracker."""
        self.events = []
        self.original_shape = None
        self.current_shape = None
        if source_name:
            self.source_name = source_name
        self._record_event(
            event_type="reset",
            description="Lineage tracker reset",
            affected_columns=[],
        )