package com.tactimind.dto;

import lombok.Builder;
import lombok.Data;

@Data
@Builder
public class ScoutPlayerDTO {
    private Long id;
    private String name;
    private Integer age;
    private String club;
    private String position;
    private String nationality;
    private Integer rating;
    private Integer adaptability;
    private Integer speed;
    private Integer endurance;
    private Double marketValue;
    private Boolean trending;
}
